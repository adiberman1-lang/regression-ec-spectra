% Exercise: Linear vs Ridge vs Lasso vs Elastic Net in MATLAB
% Step 2b - Ridge regression with Leave-One-Out (LOO),
%           compared with the linear regression of step 2a

%% 0. Run step 2a first (loads the data and gives Y_pred_linear, MSE_linear, cv ...)
step2a_linear_LOO;

%% 3. Ridge Regression Implementation
% TEMPLATE: lambda_values = logspace(-2, 2, 100);
lambda_values = logspace(-2, 2, 100);     % 100 lambda values from 0.01 to 100

Y_pred_ridge    = zeros(N, 1);            % prediction for each left-out sample
MSE_train_ridge = zeros(N, 1);            % error on the 19 training samples
best_lambda_all = zeros(N, 1);            % lambda chosen in each split
beta_ridge_all  = zeros(p + 1, N);        % [intercept; coefficients] of each split

for i = 1:cv.NumTestSets
    % --- same split as in step 2a
    X_train = X(training(cv, i), :);
    Y_train = Y(training(cv, i));
    X_test  = X(test(cv, i), :);

    % --- standardize with the TRAINING mean and std only
    mu = mean(X_train);
    sd = std(X_train);
    X_train_s = (X_train - mu) ./ sd;
    X_test_s  = (X_test  - mu) ./ sd;

    % --- find the best lambda by 5-fold cross-validation on the 19 training samples
    min_mse     = inf;
    best_lambda = 0;
    for k = 1:length(lambda_values)
        % 'Learner','leastsquares' is needed: the default of fitrlinear is SVM regression
        model = fitrlinear(X_train_s, Y_train, 'Learner', 'leastsquares', ...
                           'Regularization', 'ridge', 'Solver', 'lbfgs', ...
                           'Lambda', lambda_values(k), 'KFold', 5);
        mse_cv = kfoldLoss(model);
        if mse_cv < min_mse
            min_mse     = mse_cv;
            best_lambda = lambda_values(k);
        end
    end

    % --- train the final ridge model of this split with the best lambda
    model_ridge = fitrlinear(X_train_s, Y_train, 'Learner', 'leastsquares', ...
                             'Regularization', 'ridge', 'Solver', 'lbfgs', ...
                             'Lambda', best_lambda);

    % --- predictions
    Y_pred_ridge(i)    = predict(model_ridge, X_test_s);
    MSE_train_ridge(i) = mean((Y_train - predict(model_ridge, X_train_s)).^2);

    % --- store; the intercept of fitrlinear is called Bias (not Intercept)
    best_lambda_all(i)   = best_lambda;
    beta_ridge_all(:, i) = [model_ridge.Bias; model_ridge.Beta];

    fprintf('Split %2d/%d (%s out): best lambda = %.3g\n', i, N, sampleID{i}, best_lambda);
end

%% Evaluation (Mean Squared Error)
MSE_ridge = mean((Y - Y_pred_ridge).^2);

disp('Ridge Regression MSE (test, LOO):');     disp(MSE_ridge);
disp('Ridge Regression MSE (train, mean):');   disp(mean(MSE_train_ridge));
disp('Baseline MSE (predict the mean):');      disp(MSE_base);
fprintf('Best lambda: median %.3g, range %.3g - %.3g\n', ...
        median(best_lambda_all), min(best_lambda_all), max(best_lambda_all));

disp(table(sampleID, Y, round(Y_pred_linear), round(Y_pred_ridge), ...
     'VariableNames', {'Sample', 'EC_measured', 'Linear', 'Ridge'}));

% TEMPLATE: disp([model_ridge.Intercept; model_ridge.Beta]);  -> 1952 numbers, summarise
fprintf('Non-zero coefficients (split 1): %d of %d\n', nnz(beta_ridge_all(:, 1)), p + 1);
fprintf('Largest |coefficient| (all splits): %.1f\n', max(abs(beta_ridge_all(2:end, :)), [], 'all'));

%% 4. Comparison and Visualization
figure('Name', 'Linear vs Ridge');
lim = [min([Y; Y_pred_linear; Y_pred_ridge]) max([Y; Y_pred_linear; Y_pred_ridge])];

subplot(1, 2, 1);
scatter(Y, Y_pred_linear, 'b', 'filled');  hold on;
plot(lim, lim, 'r--');                       % ideal line
title(sprintf('Linear Regression\nMSE: %.0f', MSE_linear));
xlabel('Actual EC (\muS)');  ylabel('Predicted EC (\muS)');
axis([lim lim]);  axis square;  grid on;

subplot(1, 2, 2);
scatter(Y, Y_pred_ridge, 'b', 'filled');   hold on;
plot(lim, lim, 'r--');                       % ideal line
title(sprintf('Ridge Regression\nMSE: %.0f', MSE_ridge));
xlabel('Actual EC (\muS)');  ylabel('Predicted EC (\muS)');
axis([lim lim]);  axis square;  grid on;

% Coefficients of split 1: linear vs ridge
figure('Name', 'Coefficients: Linear vs Ridge');
subplot(2, 1, 1);
stem(wl, beta_all(2:end, 1), 'filled', 'MarkerSize', 2);
title(sprintf('Linear regression coefficients, split 1 (%s out)', sampleID{1}));
ylabel('\beta');  grid on;
subplot(2, 1, 2);
plot(wl, beta_ridge_all(2:end, 1), 'LineWidth', 1.2);
title(sprintf('Ridge coefficients, split 1 (lambda = %.3g)', best_lambda_all(1)));
xlabel('Wavelength (nm)');  ylabel('\beta');  grid on;
