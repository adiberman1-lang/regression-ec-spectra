%% HW2 - חלק 6א: השוואה הוגנת בין השיטות ב-k-fold חוזר
% במקום בדיקה אחת על 38 דגימות, כל דגימה נבדקת פעם אחת בכל חזרה:
%   5-fold לפי נקודה (שתי השורות של אותה נקודה תמיד באותו צד), מרובד לפי שרוף/לא שרוף.
%   10 חזרות. בכל חזרה מגרילים מחדש את הלא-שרופות (1:3), כדי שהתוצאה לא תהיה תלויה
%   בהגרלה אחת.
% שיטות: AdaBoostM1, LogitBoost, XGBoost (הגדרות חלק 4), ועץ יחיד ורדוד.
% מדדים: AUC (בלי תלות בסף) ו-balanced accuracy (בסף 0.5), לכל חזרה בנפרד.

hw2_step1_load_split;          % טוען את T, featNames, y_all ואת קבוצות השורות של חלק 1
Xp1 = X;  yp1 = y;             % שומרים את 128 השורות של חלק 1 לעץ המצויר בסוף
rng(2026);                     % זרע אחר מחלק 1: הגרלות חדשות לכל חזרה

pyExe = getenv('PYTHON_EXE');
if ~isempty(pyExe) && pyenv().Status == "NotLoaded"
    pyenv('Version', pyExe, 'ExecutionMode', 'OutOfProcess');
end
xgb = py.importlib.import_module('xgboost');

nRep = 10;  K = 5;
methods = {'AdaBoostM1', 'LogitBoost', 'XGBoost', 'SingleTree'};
nM = numel(methods);
AUC = zeros(nRep, nM);  BAL = zeros(nRep, nM);
impSum = zeros(nM, numel(featNames));          % חשיבות משתנים, מצטברת על כל ה-folds
tEns  = templateTree('MaxNumSplits', 5, 'Surrogate', 'on');

for rep = 1:nRep
    % --- הגרלה חדשה של הלא-שרופות: אותו כלל כמו בחלק 1 ---
    pick = otherRows(randperm(numel(otherRows), ratio*numel(burntRows) - numel(pairRows)));
    sel  = [burntRows; pairRows; pick];
    X = T{sel, featNames};  y = y_all(sel);
    [G, ~] = findgroups(T.POINTID(sel));
    yPoint = splitapply(@max, y, G);
    cvp = cvpartition(yPoint, 'KFold', K);     % חלוקה מרובדת של נקודות ל-5 קבוצות

    score = zeros(numel(y), nM);               % ציון "שרוף" לכל שורה, כשהיא הייתה בבדיקה
    labs  = zeros(numel(y), nM);               % התווית שהמודל חזה (0/1)
    for k = 1:K
        te = test(cvp, k);  isTe = te(G);  isTr = ~isTe;
        Xtr = X(isTr, :);  ytr = y(isTr);  Xte = X(isTe, :);

        % AdaBoostM1 ו-LogitBoost: אותן הגדרות כמו בחלקים 2-3
        for mi = 1:2
            mdl = fitcensemble(Xtr, ytr, 'Method', methods{mi}, 'Learners', tEns, ...
                               'NumLearningCycles', 100);
            [l, s] = predict(mdl, Xte);  score(isTe, mi) = s(:, 2);  labs(isTe, mi) = l;
            imp = predictorImportance(mdl);  impSum(mi, :) = impSum(mi, :) + imp / sum(imp);
        end

        % XGBoost: הגדרות חלק 4
        m = xgb.XGBClassifier(max_depth = int32(3), learning_rate = 0.1, n_estimators = int32(100), ...
                objective = 'binary:logistic', eval_metric = 'logloss', random_state = int32(123));
        m.fit(py.numpy.array(Xtr), py.numpy.array(ytr));
        p = double(m.predict_proba(py.numpy.array(Xte)));  score(isTe, 3) = p(:, 2);  labs(isTe, 3) = p(:, 2) >= 0.5;
        impSum(3, :) = impSum(3, :) + double(m.feature_importances_);

        % עץ יחיד ורדוד: עד 3 פיצולים, כך שאפשר לקרוא אותו
        tr = fitctree(Xtr, ytr, 'MaxNumSplits', 3, 'Surrogate', 'on');
        [l, s] = predict(tr, Xte);  score(isTe, 4) = s(:, 2);  labs(isTe, 4) = l;
        imp = predictorImportance(tr);
        if sum(imp) > 0, impSum(4, :) = impSum(4, :) + imp / sum(imp); end
    end

    % מדדים לחזרה הזו, על כל 128 השורות (כל אחת נחזתה כשהייתה בבדיקה)
    for mi = 1:nM
        [~, ~, ~, AUC(rep, mi)] = perfcurve(y, score(:, mi), 1);
        % AUC משתמש בציון (רק הסדר בין הדגימות חשוב). balanced accuracy משתמש בתווית
        % שהמודל עצמו נתן (ב-XGBoost: הסתברות של 0.5 ומעלה = שרוף)
        yhat = labs(:, mi);
        BAL(rep, mi) = mean([mean(yhat(y == 0) == 0), mean(yhat(y == 1) == 1)]);
    end
    fprintf('Repeat %2d/%d: AUC  Ada %.3f | Logit %.3f | XGB %.3f | Tree %.3f\n', rep, nRep, AUC(rep, :));
end

%% סיכום: ממוצע וסטיית תקן על 10 החזרות
S = table(methods', mean(AUC)', std(AUC)', min(AUC)', max(AUC)', mean(BAL)', std(BAL)', ...
    'VariableNames', {'Method', 'AUC_mean', 'AUC_sd', 'AUC_min', 'AUC_max', 'BalAcc_mean', 'BalAcc_sd'});
fprintf('\n--- Repeated grouped 5-fold CV (%d repeats, 128 rows each, unburnt re-drawn every repeat) ---\n', nRep);
disp(S);

% חשיבות משתנים ממוצעת (כל fold מנורמל לסכום 1)
impMean = impSum ./ sum(impSum, 2);
disp('Mean feature importance across all folds (rows = methods, each row sums to 1):');
disp(array2table(round(impMean, 3), 'VariableNames', featNames, 'RowNames', methods));

%% העץ היחיד, מאומן על 128 השורות של חלק 1, מוצג כטקסט שאפשר לקרוא
% view מדפיס את הכללים: בכל צומת "אם משתנה < סף, לך לצומת X, אחרת לצומת Y"
finalTree = fitctree(Xp1, yp1, 'MaxNumSplits', 3, 'Surrogate', 'on', 'PredictorNames', featNames);
disp('Single shallow tree (trained on the 128 rows of part 1):');
view(finalTree);

%% גרף: AUC של כל שיטה ב-10 החזרות
figure('Name', 'CV AUC by method');
boxplot(AUC, 'Labels', methods); hold on;
yline(0.5, 'k--', 'chance');
ylabel('AUC (10 repeats of grouped 5-fold CV)');
title('Out-of-fold AUC by method'); grid on;

figure('Name', 'Mean feature importance');
bar(impMean'); set(gca, 'XTickLabel', strrep(featNames, '_', '\_'), 'XTickLabelRotation', 30);
legend(methods, 'Location', 'northeast'); ylabel('Mean share of importance');
title('Feature importance averaged over all folds and repeats'); grid on;
