%% HW2 - חלק 5: השפעת העומק, קצב הלמידה ומספר העצים על XGBoost
% מריץ את XGBoost על אותה חלוקה בדיוק (חלק 1) עם שילובים שונים של שלושת הפרמטרים,
% ומודד על סט הבדיקה:
%   log-loss          - כמה ההסתברויות קרובות לאמת (נמוך = טוב). רציף, ולכן פחות "קופצני"
%                       מדיוק כשיש רק 10 שרופות בבדיקה
%   AUC               - שטח מתחת לעקומת ROC: היכולת לדרג שרופות מעל לא-שרופות, בלי תלות בסף.
%                       0.5 = ניחוש, 1 = מושלם
%   balanced accuracy - בסף 0.5, כמו בחלקים 2-4
hw2_step1_load_split;

pyExe = getenv('PYTHON_EXE');
if ~isempty(pyExe) && pyenv().Status == "NotLoaded"
    pyenv('Version', pyExe, 'ExecutionMode', 'OutOfProcess');
end
xgb = py.importlib.import_module('xgboost');
Xtrain_py = py.numpy.array(Xtrain);
Ytrain_py = py.numpy.array(Ytrain);
Xtest_py  = py.numpy.array(Xtest);

depths = [1 2 3 5 8];                % עומק העצים
rates  = [0.01 0.1 0.3 1];           % קצב למידה
nTrees = [10 25 50 100 200 400];     % מספר עצים

% log-loss של סט הבדיקה (ממוצע על הדגימות), עם הגבלה כדי לא לקבל log(0)
logloss = @(y, p) -mean(y .* log(max(p, 1e-15)) + (1 - y) .* log(max(1 - p, 1e-15)));

rows = [];
for d = depths
    for r = rates
        for n = nTrees
            m = xgb.XGBClassifier(max_depth = int32(d), learning_rate = r, ...
                    n_estimators = int32(n), objective = 'binary:logistic', ...
                    eval_metric = 'logloss', random_state = int32(123));
            m.fit(Xtrain_py, Ytrain_py);
            pTest  = double(m.predict_proba(Xtest_py));   pTest  = pTest(:, 2);
            pTrain = double(m.predict_proba(py.numpy.array(Xtrain))); pTrain = pTrain(:, 2);
            [~, ~, ~, auc] = perfcurve(Ytest, pTest, 1);
            yhat = double(pTest >= 0.5);
            balAcc = mean([mean(yhat(Ytest == 0) == 0), mean(yhat(Ytest == 1) == 1)]);
            rows = [rows; d, r, n, logloss(Ytrain, pTrain), logloss(Ytest, pTest), auc, balAcc]; %#ok<AGROW>
        end
    end
end
R = array2table(rows, 'VariableNames', ...
    {'depth', 'learning_rate', 'n_trees', 'train_logloss', 'test_logloss', 'test_AUC', 'test_balAcc'});

%% סיכום
fprintf('\n--- XGBoost sweep: %d models on the same train/test split ---\n', height(R));
disp('Best 8 by test log-loss:');
disp(sortrows(R, 'test_logloss')(1:8, :));
disp('Worst 5 by test log-loss:');
disp(sortrows(R, 'test_logloss', 'descend')(1:5, :));
fprintf('Test AUC: min %.3f, median %.3f, max %.3f\n', min(R.test_AUC), median(R.test_AUC), max(R.test_AUC));

% השפעת כל פרמטר לבד: חציון על פני כל השילובים של שני האחרים
for v = {'depth', 'learning_rate', 'n_trees'}
    g = groupsummary(R, v{1}, 'median', {'train_logloss', 'test_logloss', 'test_AUC'});
    fprintf('\nMedian by %s:\n', v{1}); disp(g(:, [1 3 4 5]));
end

% הנקודה של חלק 4 (עומק 3, קצב 0.1, 100 עצים)
disp('Part 4 settings (depth 3, rate 0.1, 100 trees):');
disp(R(R.depth == 3 & R.learning_rate == 0.1 & R.n_trees == 100, :));

%% גרף 1: log-loss מול מספר העצים, לכל קצב למידה (עומק 3)
figure('Name', 'XGBoost: log-loss vs trees', 'Position', [100 100 1100 420]);
cols = lines(numel(rates));
subplot(1, 2, 1); hold on;
for k = 1:numel(rates)
    s = R(R.depth == 3 & R.learning_rate == rates(k), :);
    plot(s.n_trees, s.test_logloss, '-o', 'Color', cols(k, :), 'LineWidth', 1.5);
    plot(s.n_trees, s.train_logloss, '--', 'Color', cols(k, :), 'LineWidth', 1, 'HandleVisibility', 'off');
end
set(gca, 'XScale', 'log'); xlabel('Number of trees'); ylabel('Log-loss');
legend(compose('rate %.2g (test)', rates), 'Location', 'northwest');
title('Depth 3: solid = test, dashed = train'); grid on; box on;

%% גרף 2: AUC של הבדיקה לפי עומק וקצב למידה (100 עצים)
subplot(1, 2, 2);
A = zeros(numel(depths), numel(rates));
for i = 1:numel(depths)
    for k = 1:numel(rates)
        A(i, k) = R.test_AUC(R.depth == depths(i) & R.learning_rate == rates(k) & R.n_trees == 100);
    end
end
h = heatmap(string(rates), string(depths), round(A, 2));
h.XLabel = 'Learning rate'; h.YLabel = 'Max depth'; h.Title = 'Test AUC (100 trees)';
h.ColorLimits = [0.3 0.8];
