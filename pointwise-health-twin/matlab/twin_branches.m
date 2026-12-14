function [codes, probabilities] = twin_branches(model, query, mode, last)
% SPDX-License-Identifier: MIT
% Conditional probabilities of each export under every protected state.
% Codes 1, 2, 3 mean yes, no and withheld. A copy repeats the last code.
if query == 3
    if mode ~= 7 || last == 0
        error('health_twin:InvalidCopy', 'A repeat must copy an earlier export.');
    end
    codes = last;
    probabilities = ones(1, model.num_states);
elseif mode == 6
    codes = 3;
    probabilities = ones(1, model.num_states);
elseif mode >= 1 && mode <= 5
    original = model.rates{query, 1 + (last == 1)};
    keep = model.fidelities(mode);
    yes = keep .* original + (1 - keep) .* (1 - original);
    codes = [1, 2];
    probabilities = [yes; 1 - yes];
else
    error('health_twin:InvalidMode', 'The mode is outside the registered menu.');
end
end
