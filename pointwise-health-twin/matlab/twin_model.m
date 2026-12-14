function model = twin_model(caseName, profile, file)
% SPDX-License-Identifier: MIT
% Load one public synthetic scenario. Keys are listed in the shared pilot.json.
% Example: model = twin_model('wearable', 'limited_context');
if nargin < 3
    file = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'fixtures', 'pilot.json');
end
raw = fileread(file);
fixture = jsondecode(raw);
if ~isfield(fixture.cases, caseName) || ~isfield(fixture.profiles, profile)
    error('health_twin:UnknownScenario', 'Unknown signal model or recipient profile.');
end
spec = fixture.cases.(caseName);
states = fixture.states(:);
numStates = numel(states);
profiles = fixture.profiles.(profile);
priors = zeros(numel(profiles), numStates);
for row = 1:numel(profiles)
    priors(row, :) = number_row(profiles{row}, numStates);
end
if numStates < 2 || numel(unique(states)) ~= numStates || isempty(priors) || ...
        any(priors(:) <= 0) || any(abs(sum(priors, 2) - 1) > 1e-12)
    error('health_twin:InvalidPrior', 'Use distinct states and positive prior vertices that sum to one.');
end

queries = {'activity', 'sleep', 'repeat'};
[known, schedule] = ismember(spec.schedule(:), queries);
if isempty(schedule) || ~all(known) || schedule(1) == 3
    error('health_twin:InvalidSchedule', 'A schedule must start with a registered fresh request.');
end
contexts = {'usual', 'after_yes'};
rates = cell(2, 2);
for q = 1:2
    for c = 1:2
        rates{q, c} = number_row(spec.channels.(queries{q}).(contexts{c}), numStates);
        if any(rates{q, c} <= 0 | rates{q, c} >= 1)
            error('health_twin:InvalidChannel', 'Conditional flag probabilities must lie inside (0, 1).');
        end
    end
end
outcomes = {'yes', 'no', 'withheld'};
for q = unique(schedule(:))'
    template = fixture.templates.(queries{q});
    if ~isequal(sort(fieldnames(template)), sort(outcomes(:))) || ...
            numel(unique(struct2cell(template))) ~= 3
        error('health_twin:InvalidTemplate', 'Use one distinct template for each registered export.');
    end
end
budget = twin_number(fixture.chi2_budget);
if budget < 0
    error('health_twin:InvalidBudget', 'The privacy budget must be nonnegative.');
end
model = struct('case_name', caseName, 'profile', profile, 'fixture_path', file, ...
    'priors', priors, 'nominal', mean(priors, 1), 'schedule', schedule, ...
    'num_states', numStates, 'queries', {queries}, 'outcomes', {outcomes}, ...
    'rates', {rates}, 'templates', fixture.templates, 'budget', budget, ...
    'fidelities', [1, 7/8, 3/4, 5/8, 9/16, 0], ...
    'modes', {{'exact', 'noise_7_8', 'noise_3_4', 'noise_5_8', 'noise_9_16', 'withhold', 'copy'}}, ...
    'num_fresh', sum(schedule ~= 3));
end

function row = number_row(tokens, expected)
if ~iscell(tokens) || numel(tokens) ~= expected
    error('health_twin:InvalidRow', 'Fixture vectors must contain one entry per protected state.');
end
row = cellfun(@twin_number, reshape(tokens, 1, []));
end
