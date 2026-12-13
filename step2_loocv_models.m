% Exercise: Linear vs Ridge vs Lasso vs Elastic Net in MATLAB
% Step 2 - Fit the four models and compare their test MSE
%          with Leave-One-Out (LOO): train on 19 samples, predict the 20th,
%          repeat 20 times so every sample is predicted once.

%% 0. Load the data (runs step 1: creates X, Y, wl, sampleID, group, site, depth)
step1_load_data;

%% 1. Use every 10 nm (450, 460, ..., 2400 nm)
% The 1 nm bands are ~10x oversampled (the spectra are already smoothed
% with a 21-point Savitzky-Golay filter), so neighbouring bands carry the
% same information. With 1951 near-identical columns Lasso/ElasticNet do
% not converge. Every 10 nm keeps p = 196 >> N = 20, and neighbouring
% bands are still almost perfectly correlated -> the multicollinearity
% problem is fully kept.
keep = mod(wl - 450, 10) == 0;
X  = X(:, keep);
wl = wl(keep);
[N, p] = size(X);
fprintf('Using p = %d bands (every 10 nm), N = %d samples\n', p, N);

%% 2. Settings
kGrid     = logspace(-3, 5, 50);   % Ridge penalties to try (k in MATLAB's ridge)
alphaENet = 0.5;                   % Elastic Net mix: 1 = Lasso, ->0 = Ridge
models    = {'OLS', 'Ridge', 'Lasso', 'ElasticNet'};
nM        = numel(models);

Y_pred    = zeros(N, nM);          % prediction for the left-out sample
train_MSE = zeros(N, nM);          % error on the 19 training samples
best_hp   = nan(N, nM);            % chosen k (Ridge) or lambda (Lasso/ENet)
n_bands   = nan(N, nM);            % number of non-zero coefficients

%% 3. Leave-One-Out loop
for i = 1:N
    % --- split: sample i is the test set, the other 19 are the training set
    trainIdx = true(N, 1);  trainIdx(i) = false;
    X_train = X(trainIdx, :);   Y_train = Y(trainIdx);
    X_test  = X(i, :);
    n = numel(Y_train);

    % --- standardize with the TRAINING mean and std only (template: zscore)
    mu = mean(X_train);   sd = std(X_train);
    X_train_s = (X_train - mu) ./ sd;
    X_test_s  = (X_test  - mu) ./ sd;

    % ============ (a) Ordinary linear regression ============
    % TEMPLATE: X_int = [ones(N,1), X];  beta = X_int \ Y
    % With p > n there are infinitely many exact solutions. pinv returns the
    % one with the smallest coefficients (minimum norm). '\' would return
    % another one, using only 19 arbitrary bands.
    X_train_int = [ones(n, 1), X_train_s];
    beta_lin = pinv(X_train_int) * Y_train;
    Y_pred(i, 1)    = [1, X_test_s] * beta_lin;
    train_MSE(i, 1) = mean((X_train_int * beta_lin - Y_train).^2);
    n_bands(i, 1)   = p;

    % ============ (b) Ridge regression ============
    % Choose k by an inner LOO on the 19 training samples only
    cvErr = zeros(size(kGrid));
    for j = 1:n
        inn = true(n, 1);  inn(j) = false;
        B = ridge(Y_train(inn), X_train(inn, :), kGrid, 0);  % row 1 = intercept
        predj = B(1, :) + X_train(j, :) * B(2:end, :);
        cvErr = cvErr + (predj - Y_train(j)).^2;
    end
    [~, best] = min(cvErr);
    k_best = kGrid(best);
    b = ridge(Y_train, X_train, k_best, 0);
    Y_pred(i, 2)    = b(1) + X_test * b(2:end);
    train_MSE(i, 2) = mean((b(1) + X_train * b(2:end) - Y_train).^2);
    best_hp(i, 2)   = k_best;
    n_bands(i, 2)   = p;

    % ============ (c) Lasso  and  (d) Elastic Net ============
    % lasso() standardizes internally and picks lambda by inner CV.
    % 'CV', n -> n folds of 1 sample = inner Leave-One-Out.
    alphas = [1, alphaENet];
    for m = 1:2
        [B, FitInfo] = lasso(X_train, Y_train, 'Alpha', alphas(m), ...
                             'CV', n, 'NumLambda', 50, 'LambdaRatio', 1e-3, ...
                             'Standardize', true);
        idx = FitInfo.IndexMinMSE;                 % lambda with lowest CV error
        b0  = FitInfo.Intercept(idx);
        col = 2 + m;                               % column 3 = Lasso, 4 = ENet
        Y_pred(i, col)    = b0 + X_test * B(:, idx);
        train_MSE(i, col) = mean((b0 + X_train * B(:, idx) - Y_train).^2);
        best_hp(i, col)   = FitInfo.Lambda(idx);
        n_bands(i, col)   = nnz(B(:, idx));
    end

    fprintf('Fold %2d/%d (%s) done\n', i, N, sampleID{i});
end

%% 4. Results
% Baseline: predict the mean EC of the 19 training samples (no spectra)
Y_base = (sum(Y) - Y) / (N - 1);

test_MSE  = mean((Y_pred - Y).^2);
test_RMSE = sqrt(test_MSE);
R2_test   = 1 - sum((Y_pred - Y).^2) / sum((Y - mean(Y)).^2);
base_MSE  = mean((Y_base - Y).^2);

Results = table(models', mean(train_MSE)', test_MSE', test_RMSE', R2_test', ...
    median(n_bands)', 'VariableNames', ...
    {'Model','Train_MSE','Test_MSE','Test_RMSE_uS','R2_test','Median_bands_used'});
disp(Results);
fprintf('Baseline (predict training mean): Test MSE = %.0f, RMSE = %.0f uS\n', ...
        base_MSE, sqrt(base_MSE));

%% 5. Plots
figure('Name', 'Train vs Test MSE');
bar([mean(train_MSE); test_MSE]');
set(gca, 'XTickLabel', models);
yline(base_MSE, '--k', 'Baseline (mean)');
legend('Train MSE', 'Test MSE (LOO)', 'Location', 'northwest');
ylabel('MSE (\muS^2)');  title('Train vs. test error');

figure('Name', 'Observed vs Predicted');
isBurn = strcmp(group, 'B');
for m = 1:nM
    subplot(2, 2, m); hold on;
    plot(Y(isBurn),  Y_pred(isBurn, m),  'o', 'MarkerFaceColor', [0.85 0.33 0.10]);
    plot(Y(~isBurn), Y_pred(~isBurn, m), 's', 'MarkerFaceColor', [0.47 0.67 0.19]);
    lim = [min([Y; Y_pred(:, m)]) max([Y; Y_pred(:, m)])];
    plot(lim, lim, 'k--');
    xlabel('Observed EC (\muS)');  ylabel('Predicted EC (\muS)');
    title(sprintf('%s  (RMSE = %.0f)', models{m}, test_RMSE(m)));
    if m == 1, legend('Burnt', 'Green', '1:1', 'Location', 'northwest'); end
    axis square; box on;
end
