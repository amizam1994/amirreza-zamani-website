function measure = twin_privacy_oracle(priors)
% SPDX-License-Identifier: MIT
% Build measure(likelihood) over the continuous convex hull of prior rows.
% Output order is Pearson chi-square, maximum lift (exp(PML)), TV,
% squared Hellinger and posterior-to-prior KL in nats.
% At fixed prior mean likelihood, each objective is linear in mixing weights
% for a fixed event. Its maximum is attained using at most two prior vertices.
[n, states] = size(priors);
if n < 1 || states < 2 || any(priors(:) <= 0) || any(abs(sum(priors, 2) - 1) > 1e-12)
    error('health_twin:InvalidPrior', 'Expected strictly positive probability rows.');
end
[left, right] = find(tril(true(n), -1));
events = false(states, 2^states - 2);
for s = 1:states
    events(s, :) = bitget(1:(2^states - 2), s) > 0;
end
events = double(events);
priorEvents = priors * events;
measure = @measure_likelihood;

    function result = measure_likelihood(weights)
        weights = weights(:);
        if numel(weights) ~= states || any(~isfinite(weights)) || ...
                any(weights < 0) || max(weights) <= 0
            error('health_twin:InvalidLikelihood', 'Expected a nonzero likelihood vector.');
        end
        weights = weights ./ max(weights);
        if all(weights == weights(1))
            result = [0, 1, 0, 0, 0];
            return
        end
        means = priors * weights;
        moments = priors * (weights .^ 2);
        rootMoments = priors * sqrt(weights);
        weightLog = zeros(size(weights));
        positive = weights > 0;
        weightLog(positive) = weights(positive) .* log(weights(positive));
        logMoments = priors * weightLog;
        weightedEvents = bsxfun(@times, priors, weights') * events;
        chi = max(moments ./ (means .^ 2) - 1);
        affinity = min(rootMoments ./ sqrt(means));
        kl = max(logMoments ./ means - log(means));
        vertexShift = bsxfun(@rdivide, weightedEvents, means) - priorEvents;
        variation = max(vertexShift(:));

        for pair = 1:numel(left)
            a = left(pair);
            b = right(pair);
            mean0 = means(a);
            dm = means(b) - mean0;
            second0 = moments(a);
            ds = moments(b) - second0;
            if dm ~= 0 && ds ~= 0
                t = (ds * mean0 - 2 * dm * second0) / (dm * ds);
                if 0 < t && t < 1
                    chi = max(chi, (second0 + t * ds) / (mean0 + t * dm)^2 - 1);
                end
            end
            % At fixed mean likelihood both added moments are affine
            % in the prior. Check the derivative root on this segment.
            root0 = rootMoments(a);
            dr = rootMoments(b) - root0;
            if dm ~= 0 && dr ~= 0
                t = (dm * root0 - 2 * dr * mean0) / (dm * dr);
                if 0 < t && t < 1
                    affinity = min(affinity, (root0 + t * dr) / sqrt(mean0 + t * dm));
                end
            end
            log0 = logMoments(a);
            dl = logMoments(b) - log0;
            if dm ~= 0
                t = (dl * mean0 - dm * log0 - dm * mean0) / dm^2;
                if 0 < t && t < 1
                    m = mean0 + t * dm;
                    kl = max(kl, (log0 + t * dl) / m - log(m));
                end
            end

            % For each event, maximize posterior(event) - prior(event).
            % On this segment the numerator is quadratic and the positive
            % denominator is affine. Endpoints were checked above. A
            % concave derivative numerator crossing zero gives an interior
            % maximum. Evaluate that root in a cancellation-resistant form.
            prior0 = priorEvents(a, :);
            dp = priorEvents(b, :) - prior0;
            weighted0 = weightedEvents(a, :);
            dw = weightedEvents(b, :) - weighted0;
            quadratic = -dp .* dm;
            linear = dw - dp .* mean0 - prior0 .* dm;
            constant = weighted0 - prior0 .* mean0;
            atZero = linear .* mean0 - constant .* dm;
            atOne = atZero + quadratic .* (2 * mean0 + dm);
            inside = quadratic < 0 & atZero > 0 & atOne < 0;
            if any(inside)
                rootTerm = 2 .* quadratic(inside) .* mean0;
                discriminant = rootTerm.^2 - 4 .* quadratic(inside) .* dm .* atZero(inside);
                x = 2 .* atZero(inside) ./ (-rootTerm + sqrt(max(0, discriminant)));
                candidate = ((quadratic(inside) .* x + linear(inside)) .* x + constant(inside)) ...
                    ./ (mean0 + dm .* x);
                variation = max(variation, max(candidate));
            end
        end
        result = [max(0, chi), 1 / min(means), max(0, variation), max(0, 1 - affinity), max(0, kl)];
    end
end
