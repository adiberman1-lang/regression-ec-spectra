% Exercise: Linear vs Ridge vs Lasso vs Elastic Net in MATLAB
% Step 2c - How should lambda be chosen? Two options compared:
%   A) Single LOO on all 20 samples: one LOO curve, pick the lambda with the lowest MSE.
%      Gives ONE lambda, but its MSE is optimistic (the same samples choose AND test lambda).
%   B) Nested LOO: outer LOO (test) + inner LOO on the 19 training samples (choose lambda).
%      Same as step 2b, but the inner 5-fold is replaced by an inner LOO (no randomness).

%% 0. Load the data
step1_load_data;
lambda_values = logspace(-2, 4, 100);       % 0.01 - 10,000 (template: 0.01 - 100; extended because lambda hit the upper edge)
nL = numel(lambda_values);

ridgeOpts = {'Learner', 'leastsquares', 'Regularization', 'ridge', 'Solver', 'lbfgs'};

%% A) Single LOO on all 20 samples
pred_A = zeros(N, nL);                      % prediction of sample i for every lambda
for i = 1:N
    tr = true(N, 1);  tr(i) = false;
    mu = mean(X(tr, :));   sd = std(X(tr, :));
    mdl = fitrlinear((X(tr, :) - mu) ./ sd, Y(tr), ridgeOpts{:}, 'Lambda', lambda_values);
    pred_A(i, :) = predict(mdl, (X(i, :) - mu) ./ sd);   % 1 x nL
end
lam_sorted = mdl.Lambda;                    % fitrlinear may sort the lambda vector
mse_A = mean((Y - pred_A).^2, 1);           % LOO MSE for every lambda
[mse_A_best, kA] = min(mse_A);
lambda_A = lam_sorted(kA);

%% B) Nested LOO: outer LOO for testing, inner LOO for choosing lambda
best_lambda_B = zeros(N, 1);
pred_B        = zeros(N, 1);
for i = 1:N
    tr = true(N, 1);  tr(i) = false;
    X_train = X(tr, :);   Y_train = Y(tr);   n = numel(Y_train);

    % inner LOO on the 19 training samples
    pred_in = zeros(n, nL);
    for j = 1:n
        tj = true(n, 1);  tj(j) = false;
        mu_j = mean(X_train(tj, :));   sd_j = std(X_train(tj, :));
        mdl_j = fitrlinear((X_train(tj, :) - mu_j) ./ sd_j, Y_train(tj), ...
                           ridgeOpts{:}, 'Lambda', lambda_values);
        pred_in(j, :) = predict(mdl_j, (X_train(j, :) - mu_j) ./ sd_j);
    end
    [~, k] = min(mean((Y_train - pred_in).^2, 1));
    best_lambda_B(i) = mdl_j.Lambda(k);

    % final model of this split with the chosen lambda
    mu = mean(X_train);   sd = std(X_train);
    mdl = fitrlinear((X_train - mu) ./ sd, Y_train, ridgeOpts{:}, 'Lambda', best_lambda_B(i));
    pred_B(i) = predict(mdl, (X(i, :) - mu) ./ sd);
    fprintf('Split %2d/%d (%s out): best lambda = %.3g\n', i, N, sampleID{i}, best_lambda_B(i));
end
mse_B = mean((Y - pred_B).^2);

%% Results
MSE_base = mean((Y - (sum(Y) - Y) / (N - 1)).^2);
fprintf('\n===== A) Single LOO on 20 samples =====\n');
fprintf('Chosen lambda: %.3g\n', lambda_A);
fprintf('LOO MSE at that lambda: %.0f  (optimistic: lambda was chosen on the same samples)\n', mse_A_best);
fprintf('LOO MSE over the whole lambda range: %.0f - %.0f\n', min(mse_A), max(mse_A));
fprintf('\n===== B) Nested LOO (inner LOO) =====\n');
fprintf('Test MSE: %.0f\n', mse_B);
fprintf('Best lambda: median %.3g, range %.3g - %.3g\n', ...
        median(best_lambda_B), min(best_lambda_B), max(best_lambda_B));
fprintf('Splits choosing the edge of the range: %d of %d\n', ...
        sum(best_lambda_B <= lambda_values(1) | best_lambda_B >= lambda_values(end)), N);
fprintf('\nBaseline MSE (predict the mean): %.0f\n', MSE_base);

disp(table(sampleID, Y, round(pred_B), best_lambda_B, ...
     'VariableNames', {'Sample', 'EC_measured', 'Ridge_nestedLOO', 'Lambda'}));

%% Plot: LOO MSE as a function of lambda (option A) and the lambdas chosen in option B
figure('Name', 'Lambda choice');
semilogx(lam_sorted, mse_A, 'LineWidth', 1.5);  hold on;
yline(MSE_base, '--k', 'Baseline (mean)');
xline(lambda_A, ':r', sprintf('A: \\lambda = %.3g', lambda_A));
plot(best_lambda_B, interp1(lam_sorted, mse_A, best_lambda_B), 'o', ...
     'MarkerFaceColor', [0.85 0.33 0.10]);
xlabel('\lambda');  ylabel('LOO MSE (\muS^2)');
title('LOO MSE vs \lambda (A) and the \lambda chosen in each split (B, dots)');
legend('LOO MSE (A)', 'Baseline', 'Chosen \lambda (A)', 'Chosen \lambda per split (B)', ...
       'Location', 'best');
grid on;
