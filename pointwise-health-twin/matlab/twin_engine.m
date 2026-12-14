function engine = twin_engine(model)
% SPDX-License-Identifier: MIT
% Prepare a numeric transcript enumerator for a finite registered schedule.
% Use engine.run(metric, cap, policy) with pearson, pml, tv, hellinger or kl.
% PML caps are exp(PML); Hellinger caps use squared distance.
% Policies are 'reserve', 'greedy', 'additive', or fixed mode indices 1:6.
% A two-element fixed vector sets the activity and sleep modes separately.
measure = twin_privacy_oracle(model.priors);
useFields = (16 * model.num_states + 1 <= namelengthmax());
if useFields
    riskCache = struct();
else
    riskCache = containers.Map('KeyType', 'char', 'ValueType', 'any');
end
slack = 2e-12;
modes = {'pearson', 'pml', 'tv', 'hellinger', 'kl'};
engine = struct('run', @inspect, 'risk', @risk, 'slack', slack);

    function stats = risk(joint)
        scaled = joint ./ max(joint);
        key = ['x' reshape(num2hex(scaled(:)).', 1, [])];
        if useFields
            if ~isfield(riskCache, key)
                riskCache.(key) = measure(scaled);
            end
            stats = riskCache.(key);
            return
        end
        if ~isKey(riskCache, key)
            riskCache(key) = measure(scaled);
        end
        stats = riskCache(key);
    end

    function result = inspect(criterion, bound, policy)
        metric = find(strcmp(modes, criterion), 1);
        if isempty(metric) || ~isscalar(bound) || ~isfinite(bound) || bound < (metric == 2)
            error('health_twin:InvalidCap', 'Use a valid criterion and native privacy cap.');
        end
        fixed = isnumeric(policy) && isvector(policy) && any(numel(policy) == [1 2]) ...
            && all(ismember(policy, 1:6));
        if ~(fixed || (ischar(policy) && any(strcmp(policy, {'reserve','greedy','additive'}))))
            error('health_twin:InvalidPolicy', 'Unknown schedule policy.');
        end
        if strcmp(policy, 'additive') && metric ~= 1
            error('health_twin:InvalidPolicy', 'The additive comparison uses a Pearson cap.');
        end
        origin = ones(1, model.num_states);
        horizon = numel(model.schedule);
        floorMode = 0;
        firstFail = Inf;
        if strcmp(policy, 'reserve')
            for candidate = 1:6
                if safe_suffix(1, 0, origin, candidate)
                    floorMode = candidate;
                    break
                end
            end
        end
        correct = 0;
        decoded = 0;
        supplied = 0;
        exactMass = 0;
        scored = 0;
        terminal = 0;
        peak = [0, 1, 0, 0, 0];
        prefixes = 0;
        leaves = 0;
        breaches = 0;
        aboveEventLimit = 0;
        walk(1, 0, origin, 1);
        if abs(terminal - 1) > 1e-10 || abs(scored - model.num_fresh) > 1e-10
            error('health_twin:ProbabilityMass', 'Transcript enumeration lost probability mass.');
        end
        result = struct('correct', correct/scored, 'bayes', decoded/scored, ...
            'coverage', supplied/scored, 'exact_mode', exactMass/scored, ...
            'peak', peak, 'prefixes', prefixes, 'leaves', leaves, ...
            'breaches', breaches, 'above_event_limit', aboveEventLimit, 'floor', floorMode, ...
            'first_rejected_risk', firstFail);

        function pass = within(jointChild)
            measured = risk(jointChild);
            pass = measured(metric) <= bound + slack;
            if ~pass
                firstFail = min(firstFail, measured(metric));
            end
        end

        function pass = safe_suffix(index, lastCode, history, fixedMode)
            pass = true;
            for j = index:horizon
                requested = model.schedule(j);
                if requested == 3
                    continue
                end
                [symbols, laws] = twin_branches(model, requested, fixedMode, lastCode);
                for branch = 1:numel(symbols)
                    child = history .* laws(branch, :);
                    if ~within(child) || ~safe_suffix(j + 1, symbols(branch), child, fixedMode)
                        pass = false;
                        return
                    end
                end
                return
            end
        end

        function [mode, symbols, laws, product] = select(index, lastCode, history, product)
            requested = model.schedule(index);
            if requested == 3
                mode = 7;
                [symbols, laws] = twin_branches(model, requested, mode, lastCode);
                return
            end
            if fixed
                mode = policy(min(numel(policy), requested));
                [symbols, laws] = twin_branches(model, requested, mode, lastCode);
                return
            end
            for mode = 1:6
                [symbols, laws] = twin_branches(model, requested, mode, lastCode);
                if strcmp(policy, 'additive')
                    factor = max(max(laws, [], 2) ./ min(laws, [], 2));
                    nextProduct = product * factor;
                    if (nextProduct - 1)^2 / (4 * nextProduct) <= bound + slack
                        product = nextProduct;
                        return
                    end
                    continue
                end
                feasible = true;
                for branch = 1:numel(symbols)
                    child = history .* laws(branch, :);
                    if ~within(child) || (floorMode > 0 && ...
                            ~safe_suffix(index + 1, symbols(branch), child, floorMode))
                        feasible = false;
                        break
                    end
                end
                if feasible
                    return
                end
            end
            error('health_twin:NoContinuation', 'The public history has no safe continuation.');
        end

        function walk(index, lastCode, history, product)
            reach = sum(model.nominal .* history);
            if index > horizon
                terminal = terminal + reach;
                leaves = leaves + 1;
                return
            end
            requested = model.schedule(index);
            [chosen, symbols, laws, nextProduct] = select(index, lastCode, history, product);
            if requested ~= 3
                keep = model.fidelities(chosen);
                rate = model.rates{requested, 1 + (lastCode == 1)};
                yes = sum(model.nominal .* history .* rate);
                no = reach - yes;
                if chosen == 6
                    decoded = decoded + max(yes, no);
                else
                    decoded = decoded + max(keep * yes, (1 - keep) * no) ...
                        + max((1 - keep) * yes, keep * no);
                end
                scored = scored + reach;
                correct = correct + reach * keep;
                supplied = supplied + reach * (chosen ~= 6);
                exactMass = exactMass + reach * (chosen == 1);
            end
            for branch = 1:numel(symbols)
                child = history .* laws(branch, :);
                stats = risk(child);
                peak = max(peak, stats);
                breaches = breaches + (stats(metric) > bound + slack);
                aboveEventLimit = aboveEventLimit + (stats(3) > 0.20 + slack);
                prefixes = prefixes + 1;
                walk(index + 1, symbols(branch), child, nextProduct);
            end
        end
    end
end
