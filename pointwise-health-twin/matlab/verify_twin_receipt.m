function checks = verify_twin_receipt(path, caseName, profile)
% SPDX-License-Identifier: MIT
% Replay an existing receipt with MATLAB or GNU Octave using numeric checks.
% Run: addpath('matlab'); verify_twin_receipt('examples/wearable_limited_context.json')
% Supply caseName and profile to require an external expected identity.
receipt = jsondecode(fileread(path));
% JSON decoders escape the reserved MATLAB keyword used in the fixture.
caseKey = matlab.lang.makeValidName('case');
require_fields(receipt, {'budget_chi2', caseKey, 'license', 'model_sha256', ...
    'policy', 'profile', 'reserve_mode', 'schema', 'steps'});
receiptCase = receipt.(caseKey);
if nargin < 2
    caseName = receiptCase;
end
if nargin < 3
    profile = receipt.profile;
end
model = twin_model(caseName, profile);
measure = twin_privacy_oracle(model.priors);
tol = 2e-12;
require(strcmp(receiptCase, caseName) && strcmp(receipt.profile, profile), ...
    'Unexpected signal model or recipient profile.');
require(strcmp(receipt.license, 'SPDX-License-Identifier: CC0-1.0'), 'Unexpected fixture licence.');
require(strcmp(receipt.schema, '1.0') && strcmp(receipt.model_sha256, fixture_hash(model.fixture_path)) ...
    && abs(twin_number(receipt.budget_chi2) - model.budget) <= tol, 'Wrong model, budget or receipt schema.');
require(any(strcmp(receipt.policy, {'reserve','greedy'})), 'Unknown receipt policy.');
steps = receipt.steps;
require(numel(steps) == numel(model.schedule), 'Incomplete or extra schedule entries.');
checks = zeros(numel(steps), 4);
weights = ones(1, model.num_states);
last = 0;
peak = 0;
for k = 1:numel(steps)
    entry = steps(k);
    require_fields(entry, {'chi2','index','mode','nominal','outcome','peak_chi2', ...
        'preflight','request','text','tv_interval'});
    query = model.schedule(k);
    queryName = model.queries{query};
    require(entry.index == k && strcmp(entry.request, queryName), 'Unexpected request or order.');
    [known, mode] = ismember(entry.mode, model.modes);
    require(known && ((mode == 7) == (query == 3)), 'Unregistered response mode.');
    [symbols, laws] = twin_branches(model, query, mode, last);
    successor = bsxfun(@times, weights, laws);
    preflight = zeros(numel(symbols), 5);
    for y = 1:numel(symbols)
        preflight(y, :) = measure(successor(y, :));
    end
    require(all(preflight(:, 1) <= model.budget + tol), 'The release admits an unsafe output.');
    observed = find(strcmp(entry.outcome, model.outcomes(symbols)), 1);
    require(~isempty(observed), 'The recorded output is impossible.');
    require(strcmp(entry.text, model.templates.(queryName).(entry.outcome)), ...
        'The exported wording is outside the registered templates.');
    stats = preflight(observed, :);
    weights = successor(observed, :) ./ max(successor(observed, :));
    peak = max(peak, stats(1));
    require(abs(twin_number(entry.chi2) - stats(1)) <= tol && ...
        abs(twin_number(entry.peak_chi2) - peak) <= tol, 'Incorrect prefix risk.');
    enclosure = cellfun(@twin_number, entry.tv_interval);
    require(numel(enclosure) == 2 && 0 <= enclosure(1) && enclosure(1) <= enclosure(2) && ...
        enclosure(2) <= 1 && enclosure(2) - enclosure(1) <= 2^-20 + tol && ...
        enclosure(1) <= stats(3) + tol && stats(3) <= enclosure(2) + tol, 'Incorrect TV enclosure.');
    posterior = model.nominal .* weights;
    posterior = posterior ./ sum(posterior);
    nominal = cellfun(@twin_number, entry.nominal.posterior(:))';
    require(numel(nominal) == model.num_states && all(abs(nominal - posterior) <= tol), ...
        'The reference posterior is inconsistent with the receipt.');
    checks(k, :) = [stats(1), stats(2), stats(3), peak];
    last = symbols(observed);
end
if nargout == 0
    fprintf('PASS: %d registered releases and all possible outputs of each chosen mode.\n', numel(steps));
    disp('Columns: Pearson chi-square, lift, TV, highest Pearson chi-square so far');
    disp(checks);
end
end

function require(condition, message)
if ~condition
    error('health_twin:ReceiptMismatch', '%s', message);
end
end

function require_fields(item, expected)
require(isstruct(item) && isscalar(item) && isequal(sort(fieldnames(item)), sort(expected(:))), ...
    'Unexpected receipt fields.');
end

function digest = fixture_hash(path)
file = fopen(path, 'rb');
if file < 0
    error('health_twin:FixtureFile', 'Cannot read the registered model.');
end
guard = onCleanup(@() fclose(file));
bytes = fread(file, Inf, '*uint8');
if exist('OCTAVE_VERSION', 'builtin')
    digest = hash('sha256', char(bytes(:)'));
else
    md = javaMethod('getInstance', 'java.security.MessageDigest', 'SHA-256');
    md.update(typecast(bytes, 'int8'));
    digest = lower(reshape(dec2hex(typecast(md.digest(), 'uint8'), 2).', 1, []));
end
clear guard
end
