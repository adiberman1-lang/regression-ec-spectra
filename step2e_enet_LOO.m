% Exercise: Linear vs Ridge vs Lasso vs Elastic Net in MATLAB
% Step 2e - Elastic Net regression with Leave-One-Out (LOO)
% Same code as the Lasso step (2d), with Alpha = 0.5: half Lasso (L1) and half Ridge (L2).
% Outer LOO, standardization with the training data only, lambda chosen by 5-fold CV
% inside each split, same lambda range.

%% 0. Load the data (step 1 creates X, Y, wl, sampleID, group ...)
step1_load_data;
[N, p] = size(X);
cv = cvpartition(N, 'LeaveOut');                 % same 20 splits as steps 2a-2c
MSE_base = mean((Y - (sum(Y) - Y) / (N - 1)).^2); % baseline: predict the mean

%% Elastic Net Regression Implementation
alpha_enet    = 0.5;                              % 1 = Lasso, -> 0 = Ridge
lambda_values = logspace(-2, 2, 100);             % same range as Ridge (template)

Y_pred_enet    = zeros(N, 1);
MSE_train_enet = zeros(N, 1);
best_lambda_all = zeros(N, 1);
beta_enet_all  = zeros(p + 1, N);                % [intercept; coefficients] per split
n_selected      = zeros(N, 1);                    % number of non-zero coefficients

tic;
for i = 1:cv.NumTestSets
    X_train = X(training(cv, i), :);
    Y_train = Y(training(cv, i));
    X_test  = X(test(cv, i), :);

    % standardize with the TRAINING mean and std only
    mu = mean(X_train);   sd = std(X_train);
    X_train_s = (X_train - mu) ./ sd;
    X_test_s  = (X_test  - mu) ./ sd;

    % lasso() fits all 100 lambdas at once and runs the 5-fold CV itself.
    % 'Alpha', 0.5 = Elastic Net (penalty = lambda*(0.5*sum|b| + 0.25*sum b^2)).
    % 'Standardize', false: the data is already standardized above.
    [B, FitInfo] = lasso(X_train_s, Y_train, 'Alpha', alpha_enet, 'Lambda', lambda_values, ...
                         'CV', 5, 'Standardize', false);

    idx         = FitInfo.IndexMinMSE;            % lambda with the lowest 5-fold CV MSE
    best_lambda = FitInfo.Lambda(idx);
    b0          = FitInfo.Intercept(idx);
    b           = B(:, idx);

    Y_pred_enet(i)    = b0 + X_test_s * b;
    MSE_train_enet(i) = mean((Y_train - (b0 + X_train_s * b)).^2);
    best_lambda_all(i) = best_lambda;
    beta_enet_all(:, i) = [b0; b];
    n_selected(i)      = nnz(b);

    fprintf('Split %2d/%d (%s out): best lambda = %.3g, wavelengths selected = %d  (%.0f s)\n', ...
            i, N, sampleID{i}, best_lambda, n_selected(i), toc);
end

%% Evaluation (Mean Squared Error)
MSE_enet = mean((Y - Y_pred_enet).^2);

disp('Elastic Net MSE (test, LOO):');     disp(MSE_enet);
disp('Elastic Net MSE (train, mean):');   disp(mean(MSE_train_enet));
disp('Baseline MSE (predict the mean):');      disp(MSE_base);
fprintf('Best lambda: median %.3g, range %.3g - %.3g\n', ...
        median(best_lambda_all), min(best_lambda_all), max(best_lambda_all));
fprintf('Splits choosing the edge of the lambda range: %d of %d\n', ...
        sum(best_lambda_all <= lambda_values(1) | best_lambda_all >= lambda_values(end)), N);
fprintf('Wavelengths selected per split: median %d, range %d - %d (of %d)\n', ...
        median(n_selected), min(n_selected), max(n_selected), p);
fprintf('Splits where NO wavelength was selected (model = mean): %d of %d\n', sum(n_selected == 0), N);

disp(table(sampleID, Y, round(Y_pred_enet), n_selected, best_lambda_all, ...
     'VariableNames', {'Sample', 'EC_measured', 'ElasticNet', 'N_wavelengths', 'Lambda'}));

% Which wavelengths are selected, and how often (out of 20 splits)?
sel_count = sum(beta_enet_all(2:end, :) ~= 0, 2);
[cnt, order] = sort(sel_count, 'descend');
top = order(cnt > 0);
top = top(1:min(15, numel(top)));
disp('Most frequently selected wavelengths:');
disp(table(wl(top), sel_count(top), 'VariableNames', {'Wavelength_nm', 'Times_selected_of_20'}));

%% Plots
figure('Name', 'Elastic Net - measured vs predicted');
lim = [min([Y; Y_pred_enet]) max([Y; Y_pred_enet])];
scatter(Y, Y_pred_enet, 'b', 'filled');  hold on;
plot(lim, lim, 'r--');
title(sprintf('Elastic Net (alpha = 0.5)\nMSE: %.0f', MSE_enet));
xlabel('Actual EC (\muS)');  ylabel('Predicted EC (\muS)');
axis([lim lim]);  axis square;  grid on;

figure('Name', 'Elastic Net coefficients and selection frequency');
subplot(2, 1, 1);
stem(wl, beta_enet_all(2:end, 1), 'filled', 'MarkerSize', 3);
title(sprintf('Elastic Net coefficients, split 1 (%s out, lambda = %.3g): %d wavelengths', ...
      sampleID{1}, best_lambda_all(1), n_selected(1)));
ylabel('\beta');  grid on;
subplot(2, 1, 2);
stem(wl, sel_count, 'filled', 'MarkerSize', 3);
title('How many of the 20 splits selected each wavelength');
xlabel('Wavelength (nm)');  ylabel('Times selected');  ylim([0 N]);  grid on;
