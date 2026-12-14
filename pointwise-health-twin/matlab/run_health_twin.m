function run_health_twin(outputDir)
% SPDX-License-Identifier: MIT
% Rerun the complete synthetic study in MATLAB or GNU Octave.
% From the repository root, enter: addpath('matlab'); run_health_twin
% An optional directory argument changes where the CSV files are written.
root = fileparts(fileparts(mfilename('fullpath')));
if nargin < 1
    outputDir = fullfile(root, 'out_matlab');
end
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end
fixture = fullfile(root, 'fixtures', 'pilot.json');
spec = jsondecode(fileread(fixture));
cases = fieldnames(spec.cases);
profiles = fieldnames(spec.profiles);
metrics = {'pearson', 'pml', 'tv', 'hellinger', 'kl'};
delta = (0:50) / 100;
eventCap = 0.20;
liftCap = 1.25;
tol = 2e-12;

[grid, closeGrid] = csv_file(outputDir, 'matlab_grid.csv', ...
    ['spdx,case,profile,accountant,design_delta,native_cap,correct_supplied,bayes_accuracy,' ...
     'coverage,peak_chi2,peak_lift,peak_tv,peak_h2,peak_kl_nats,prefixes,above_20pp_tv,reserve_mode']);
[results, closeResults] = csv_file(outputDir, 'matlab_comparison.csv', ...
    ['spdx,case,profile,target,accountant,native_cap,reported_policy,bayes_accuracy,' ...
     'active_bayes_accuracy,public_bayes_forecast,peak_chi2,peak_lift,peak_tv,peak_h2,peak_kl_nats']);
[pilot, closePilot] = csv_file(outputDir, 'matlab_pilot.csv', ...
    ['spdx,case,profile,policy,accuracy,coverage,worst_chi2,breached_prefixes,prefixes']);
licence = 'SPDX-License-Identifier: CC0-1.0';

for c = 1:numel(cases)
    for r = 1:numel(profiles)
        model = twin_model(cases{c}, profiles{r}, fixture);
        engine = twin_engine(model);
        minPrior = min(model.priors(:));
        public = public_forecast(model);
        write_pilot(pilot, licence, model, engine, public);

        % Universal calibrations under a shared design value d.
        % Relative calibration can also use method-specific analytic caps.
        caps = [4 .* delta.^2; 1 ./ (1 - delta); delta; delta.^2 ./ 2; 2 .* delta.^2];
        shift = (liftCap - 1) * minPrior;
        anchors = [(liftCap - 1)^2 * minPrior / (1 - minPrior), liftCap, shift, ...
            minPrior * (sqrt(liftCap) - 1)^2 / 2, 2 * shift^2];
        displayed = zeros(2, numel(metrics));
        for a = 1:numel(metrics)
            runs = cell(1, numel(delta) + 1);
            firstRejected = -Inf;
            for k = 1:numel(delta)
                % At a larger cap the same planner decisions hold until a
                % previously rejected branch can pass a comparison.
                if caps(a, k) + tol >= firstRejected
                    st = engine.run(metrics{a}, caps(a, k), 'reserve');
                    firstRejected = st.first_rejected_risk;
                end
                if st.breaches ~= 0 || st.bayes + tol < st.correct
                    error('health_twin:UnsafeCurve', 'An audited grid run failed.');
                end
                runs{k} = st;
                format = ['%s,%s,%s,%s,%.10g,%.17g,%.17g,%.17g,%.17g,%.17g,' ...
                    '%.17g,%.17g,%.17g,%.17g,%d,%d,%s\n'];
                fprintf(grid, format, ...
                    licence, model.case_name, model.profile, metrics{a}, delta(k), caps(a, k), ...
                    st.correct, st.bayes, st.coverage, st.peak, st.prefixes, st.above_event_limit, ...
                    model.modes{st.floor});
            end
            runs{end} = engine.run(metrics{a}, anchors(a), 'reserve');
            if runs{end}.peak(2) > liftCap + tol
                error('health_twin:RelativeCalibration', 'A relative calibration exceeded its cap.');
            end
            native = [caps(a, :), anchors(a)];
            eligible = find(cellfun(@(item) item.above_event_limit == 0, runs(1:end-1)));
            bestAbsolute = best_run(eligible, runs, native, tol);
            if a == 3
                % At the absolute target use the direct TV cap in the headline.
                bestAbsolute = find(abs(delta - eventCap) < tol, 1);
            end
            eligible = find(cellfun(@(item) item.peak(2) <= liftCap + tol, runs));
            bestRelative = best_run(eligible, runs, native, tol);
            keys = {'absolute', 'relative'};
            selected = [bestAbsolute, bestRelative];
            for t = 1:2
                k = selected(t);
                active = runs{k};
                displayed(t, a) = max(public(2), active.bayes);
                if public(2) >= active.bayes - tol
                    policy = 'public_forecast';
                    reportRisk = [0, 1, 0, 0, 0];
                else
                    policy = 'reserve';
                    reportRisk = active.peak;
                end
                format = ['%s,%s,%s,%s,%s,%.17g,%s,%.17g,%.17g,%.17g,' ...
                    '%.17g,%.17g,%.17g,%.17g,%.17g\n'];
                fprintf(results, format, ...
                    licence, model.case_name, model.profile, keys{t}, metrics{a}, native(k), policy, ...
                    displayed(t, a), active.bayes, public(2), reportRisk);
            end
        end
        fprintf(['%s / %s, absolute limit: Pearson %.2f%%, PML %.2f%%, TV %.2f%%, ' ...
            'Hellinger %.2f%%, KL %.2f%%.\n'], ...
            model.case_name, model.profile, 100 .* displayed(1, :));
        fprintf(['  Relative limit: Pearson %.2f%%, PML %.2f%%, TV %.2f%%, ' ...
            'Hellinger %.2f%%, KL %.2f%%.\n'], ...
            100 .* displayed(2, :));

        reference = fullfile(root, 'examples', [model.case_name '_' model.profile '.json']);
        verify_twin_receipt(reference, model.case_name, model.profile);
    end
end
write_binary_examples(outputDir, licence, metrics(1:3));
clear closeGrid closeResults closePilot
fprintf('Wrote 1020 grid rows, 40 matched scores, the pilot and binary examples to %s.\n', outputDir);
end

function k = best_run(eligible, runs, caps, tol)
% Break accuracy ties using the tighter native threshold.
bestScore = max(cellfun(@(item) item.bayes, runs(eligible)));
tied = eligible(cellfun(@(item) item.bayes >= bestScore - tol, runs(eligible)));
[~, location] = min(caps(tied));
k = tied(location);
end

function score = public_forecast(model)
% Dynamic programming with previous public symbol withheld/no or yes.
% Rows track raw supplied accuracy and history-aware Bayes accuracy.
cost = zeros(2);
for k = numel(model.schedule):-1:1
    query = model.schedule(k);
    if query == 3
        continue
    end
    next = zeros(2);
    for ctx = 1:2
        q = sum(model.nominal .* model.rates{query, ctx});
        next(1, ctx) = max(q + cost(1, 2), 1 - q + cost(1, 1));
        next(2, ctx) = max(q, 1 - q) + max(cost(2, :));
    end
    cost = next;
end
score = cost(:, 1) / model.num_fresh;
end

function write_pilot(file, licence, model, engine, public)
cap = model.budget;
fixed = cell(1, 6);
for mode = 1:6
    fixed{mode} = engine.run('pearson', cap, mode);
end
feasible = find(cellfun(@(item) item.breaches == 0, fixed));
bestFixed = fixed{feasible(1)};
queries = unique(model.schedule(model.schedule ~= 3));
counts = arrayfun(@(q) sum(model.schedule == q), queries);
[activity, sleep] = ndgrid(1:6, 1:6);
fixedPairs = [activity(:), sleep(:)];
allScore = model.fidelities(fixedPairs(:, queries)) * counts(:);
[~, order] = sort(allScore, 'descend');
for i = 1:numel(order)
    bestStatic = engine.run('pearson', cap, fixedPairs(order(i), :));
    if bestStatic.breaches == 0
        break
    end
end
reserve = engine.run('pearson', cap, 'reserve');
greedy = engine.run('pearson', cap, 'greedy');
additive = engine.run('pearson', cap, 'additive');
forecast = struct('correct', public(1), 'coverage', 1, 'peak', [0, 1, 0], ...
    'breaches', 0, 'prefixes', numel(model.schedule));
keys = {'reserve', 'greedy', 'best_static_by_query', 'public_forecast', 'best_fixed', ...
    'additive', 'unrestricted'};
rows = {reserve, greedy, bestStatic, forecast, bestFixed, additive, fixed{1}};
for p = 1:numel(keys)
    st = rows{p};
    fprintf(file, '%s,%s,%s,%s,%.17g,%.17g,%.17g,%d,%d\n', licence, model.case_name, ...
        model.profile, keys{p}, st.correct, st.coverage, st.peak(1), st.breaches, st.prefixes);
end
end

function write_binary_examples(outputDir, licence, metrics)
[file, closeFile] = csv_file(outputDir, 'matlab_binary_optima.csv', ...
    'spdx,example,accountant,optimal_bayes_accuracy');
names = {'rare_state_rises', 'rare_state_falls'};
priors = [1/100, 1/5];
negative = [1/400, 49/200];
positive = [1/25, 1/50];
prevalence = 1/5;
for k = 1:numel(names)
    p = priors(k);
    radius = sqrt((4/25) * p * (1 - p));
    ranges = [p-radius, p+radius; 1-(5/4)*(1-p), (5/4)*p; p-0.20, p+0.20];
    for a = 1:numel(metrics)
        endpoints = sort((ranges(a, :) - negative(k)) / (positive(k) - negative(k)));
        left = max(0, endpoints(1));
        right = min(1, endpoints(2));
        weightRight = (prevalence - left) / (right - left);
        accuracy = (1 - weightRight) * max(left, 1-left) + weightRight * max(right, 1-right);
        fprintf(file, '%s,%s,%s,%.17g\n', licence, names{k}, metrics{a}, accuracy);
    end
end
clear closeFile
end

function [handle, guard] = csv_file(directory, name, heading)
handle = fopen(fullfile(directory, name), 'w');
if handle < 0
    error('health_twin:OutputFile', 'Cannot open %s in %s.', name, directory);
end
guard = onCleanup(@() fclose(handle));
fprintf(handle, '%s\n', heading);
end
