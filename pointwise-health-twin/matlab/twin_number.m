function value = twin_number(token)
% SPDX-License-Identifier: MIT
% Read a number or a decimal/rational string from the shared fixtures.
if isnumeric(token) && isscalar(token) && isreal(token) && isfinite(token)
    value = double(token);
    return
end
if ~ischar(token) || size(token, 1) ~= 1
    error('health_twin:InvalidNumber', 'Expected a finite scalar or a rational string.');
end
parts = strsplit(token, '/');
numbers = cellfun(@str2double, parts);
if numel(numbers) > 2 || any(~isfinite(numbers)) || ~isreal(numbers) || ...
        (numel(numbers) == 2 && numbers(2) == 0)
    error('health_twin:InvalidNumber', 'Invalid fixture number: %s', token);
end
value = numbers(1) / prod(numbers(2:end));
end
