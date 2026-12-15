% Exercise: Linear vs Ridge vs Lasso vs Elastic Net in MATLAB
% Step 2a - Ordinary linear regression with Leave-One-Out (LOO)

%% 0. Load the data (step 1 creates X, Y, wl, sampleID, group ...)
step1_load_data;

% Use every 10 nm (450, 460, ..., 2400) -> p = 196, the same X for all models
keep = mod(wl - 450, 10) == 0;
X  = X(:, keep);
wl = wl(keep);
[N, p] = size(X);

%% 1. Split data into training and testing sets: Leave-One-Out
% TEMPLATE: cv = cvpartition(N, 'HoldOut', 0.3);
cv = cvpartition(N, 'LeaveOut');           % N splits: each has 19 train, 1 test

Y_pred_linear = zeros(N, 1);               % prediction for each left-out sample
MSE_train     = zeros(N, 1);               % error on the 19 training samples
beta_all      = zeros(p + 1, N);           % coefficients of every split

warning('off', 'MATLAB:rankDeficientMatrix');   % p > n: expected, explained in the report

for i = 1:cv.NumTestSets
    % TEMPLATE: X_train = X(cv.training, :);  ...
    X_train = X(training(cv, i), :);
    Y_train = Y(training(cv, i));
    X_test  = X(test(cv, i), :);
    Y_test  = Y(test(cv, i));

    % Standardize with the TRAINING mean and std only
    mu = mean(X_train);
    sd = std(X_train);
    X_train_s = (X_train - mu) ./ sd;
    X_test_s  = (X_test  - mu) ./ sd;

    % TEMPLATE: X_train_int = [ones(size(X_train, 1), 1), X_train];
    X_train_int = [ones(size(X_train_s, 1), 1), X_train_s];
    X_test_int  = [ones(size(X_test_s, 1), 1),  X_test_s];

    %% 2. Linear Regression Implementation
    beta_linear = X_train_int \ Y_train;

    % Predictions
    Y_pred_linear(i) = X_test_int * beta_linear;

    % Store for the analysis
    MSE_train(i)   = mean((Y_train - X_train_int * beta_linear).^2);
    beta_all(:, i) = beta_linear;
end

warning('on', 'MATLAB:rankDeficientMatrix');

%% 3. Evaluation (Mean Squared Error)
MSE_linear = mean((Y - Y_pred_linear).^2);      % test MSE over the 20 left-out samples

% Baseline: predict the mean EC of the 19 training samples (no spectra at all)
Y_base   = (sum(Y) - Y) / (N - 1);
MSE_base = mean((Y - Y_base).^2);

disp('Linear Regression MSE (test, LOO):');     disp(MSE_linear);
disp('Linear Regression MSE (train, mean):');   disp(mean(MSE_train));
disp('Baseline MSE (predict the mean):');       disp(MSE_base);

disp(table(sampleID, Y, round(Y_pred_linear), round(Y_pred_linear - Y), ...
     'VariableNames', {'Sample', 'EC_measured', 'EC_predicted', 'Error'}));

% TEMPLATE: disp(beta_linear);  -> 197 numbers per split, so summarise instead
fprintf('Non-zero coefficients per split: %d of %d\n', nnz(beta_all(:, 1)), p + 1);
fprintf('Largest |coefficient|: %.0f\n', max(abs(beta_all(2:end, :)), [], 'all'));

%% 4. Plots
figure('Name', 'Linear regression - LOO');
subplot(1, 2, 1);
plot(Y, Y_pred_linear, 'o', 'MarkerFaceColor', [0.85 0.33 0.10]); hold on;
lim = [min([Y; Y_pred_linear]) max([Y; Y_pred_linear])];
plot(lim, lim, 'k--');
xlabel('Measured EC (\muS)');  ylabel('Predicted EC (\muS)');
title(sprintf('Linear regression, LOO (MSE = %.0f)', MSE_linear));
axis square; box on;

subplot(1, 2, 2);
stem(wl, beta_all(2:end, 1), 'filled', 'MarkerSize', 3);
xlabel('Wavelength (nm)');  ylabel('\beta (standardized)');
title(sprintf('Coefficients, split 1 (%s left out)', sampleID{1}));
box on;
