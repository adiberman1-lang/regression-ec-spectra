%% HW2 - חלק 6ב: XGBoost עם כוונון מקונן (nested CV), על מדגם מאוזן ועל כל האוכלוסייה
% כוונון כנה: את העומק, קצב הלמידה ומספר העצים בוחרים רק בתוך האימון (לולאה פנימית),
% והלולאה החיצונית בודקת על נתונים שלא השתתפו בבחירה. בחלק 5 בחרנו לפי סט הבדיקה,
% וזה נותן תוצאה אופטימית מדי.
%   לולאה חיצונית: 5-fold לפי נקודה, מרובד, 10 חזרות
%   לולאה פנימית: 3-fold לפי נקודה על האימון בלבד, בוחרת את השילוב עם ה-AUC הגבוה ביותר
% שני מערכי נתונים:
%   A. מאוזן 1:3 (128 שורות), הלא-שרופות מוגרלות מחדש בכל חזרה
%   B. כל האוכלוסייה (5,134 שורות, 32 שרופות). חוסר האיזון מטופל במשקל:
%      scale_pos_weight = מספר הלא-שרופות / מספר השרופות באימון, כך שלכל שרופה "משקל" של
%      כ-160 לא-שרופות. המודל רואה הרבה יותר דוגמאות של קרקע "רגילה".

hw2_step1_load_split;
rng(2026);

pyExe = getenv('PYTHON_EXE');
if ~isempty(pyExe) && pyenv().Status == "NotLoaded"
    pyenv('Version', pyExe, 'ExecutionMode', 'OutOfProcess');
end
xgb = py.importlib.import_module('xgboost');

% רשת הכוונון: 3 עומקים x 2 קצבים x 3 מספרי עצים = 18 שילובים
grid = combinations([1 2 3], [0.01 0.1], [25 100 300]);
grid.Properties.VariableNames = {'depth', 'rate', 'trees'};
nRep = 10;  K = 5;  Kin = 3;

datasets = {'A_balanced_1to3', 'B_full_weighted'};
res = struct();
for ds = 1:2
    AUCt = zeros(nRep, 1); AUCd = zeros(nRep, 1);   % t = מכוונן, d = הגדרות חלק 4
    PRt  = zeros(nRep, 1); PRd  = zeros(nRep, 1);   % PR-AUC: רגיש לקבוצה הנדירה
    BALt = zeros(nRep, 1); BALd = zeros(nRep, 1);
    chosen = zeros(0, 3);
    for rep = 1:nRep
        if ds == 1
            pick = otherRows(randperm(numel(otherRows), ratio*numel(burntRows) - numel(pairRows)));
            sel  = [burntRows; pairRows; pick];
        else
            sel  = (1:height(T))';
        end
        X = T{sel, featNames};  y = y_all(sel);
        [G, ~] = findgroups(T.POINTID(sel));
        yPoint = splitapply(@max, y, G);
        cvp = cvpartition(yPoint, 'KFold', K);
        sT = zeros(numel(y), 1);  sD = zeros(numel(y), 1);

        for k = 1:K
            isTe = test(cvp, k);  isTe = isTe(G);  isTr = ~isTe;
            Xtr = X(isTr, :);  ytr = y(isTr);  Gtr = G(isTr);
            spw = 1;  if ds == 2, spw = sum(ytr == 0) / sum(ytr == 1); end

            % --- לולאה פנימית: בחירת השילוב על האימון בלבד ---
            [Gi, ~] = findgroups(Gtr);  yPi = splitapply(@max, ytr, Gi);
            cvi = cvpartition(yPi, 'KFold', Kin);
            innerAUC = zeros(height(grid), 1);
            for j = 1:Kin
                vi = test(cvi, j);  vi = vi(Gi);
                Xa = py.numpy.array(Xtr(~vi, :));  ya = py.numpy.array(ytr(~vi));
                Xb = py.numpy.array(Xtr(vi, :));
                spwi = 1;  if ds == 2, spwi = sum(ytr(~vi) == 0) / sum(ytr(~vi) == 1); end
                for g = 1:height(grid)
                    m = xgb.XGBClassifier(max_depth = int32(grid.depth(g)), learning_rate = grid.rate(g), ...
                        n_estimators = int32(grid.trees(g)), objective = 'binary:logistic', ...
                        eval_metric = 'logloss', scale_pos_weight = spwi, random_state = int32(123));
                    m.fit(Xa, ya);
                    p = double(m.predict_proba(Xb));
                    [~, ~, ~, a] = perfcurve(ytr(vi), p(:, 2), 1);
                    innerAUC(g) = innerAUC(g) + a / Kin;
                end
            end
            [~, best] = max(innerAUC);
            chosen(end+1, :) = [grid.depth(best), grid.rate(best), grid.trees(best)]; %#ok<AGROW>

            % --- אימון על כל האימון עם השילוב שנבחר, ובדיקה על הקבוצה החיצונית ---
            XtrP = py.numpy.array(Xtr);  ytrP = py.numpy.array(ytr);  XteP = py.numpy.array(X(isTe, :));
            m = xgb.XGBClassifier(max_depth = int32(grid.depth(best)), learning_rate = grid.rate(best), ...
                n_estimators = int32(grid.trees(best)), objective = 'binary:logistic', ...
                eval_metric = 'logloss', scale_pos_weight = spw, random_state = int32(123));
            m.fit(XtrP, ytrP);  p = double(m.predict_proba(XteP));  sT(isTe) = p(:, 2);

            % להשוואה: הגדרות חלק 4 (עומק 3, קצב 0.1, 100 עצים), בלי כוונון
            m = xgb.XGBClassifier(max_depth = int32(3), learning_rate = 0.1, n_estimators = int32(100), ...
                objective = 'binary:logistic', eval_metric = 'logloss', scale_pos_weight = spw, ...
                random_state = int32(123));
            m.fit(XtrP, ytrP);  p = double(m.predict_proba(XteP));  sD(isTe) = p(:, 2);
        end

        [~, ~, ~, AUCt(rep)] = perfcurve(y, sT, 1);   [~, ~, ~, AUCd(rep)] = perfcurve(y, sD, 1);
        [~, ~, ~, PRt(rep)]  = perfcurve(y, sT, 1, 'XCrit', 'reca', 'YCrit', 'prec');
        [~, ~, ~, PRd(rep)]  = perfcurve(y, sD, 1, 'XCrit', 'reca', 'YCrit', 'prec');
        bal = @(s) mean([mean(s(y == 0) < 0.5), mean(s(y == 1) >= 0.5)]);
        BALt(rep) = bal(sT);  BALd(rep) = bal(sD);
        fprintf('%s repeat %2d: AUC tuned %.3f | part-4 settings %.3f\n', datasets{ds}, rep, AUCt(rep), AUCd(rep));
    end
    res.(datasets{ds}) = struct('AUCt', AUCt, 'AUCd', AUCd, 'PRt', PRt, 'PRd', PRd, ...
                                'BALt', BALt, 'BALd', BALd, 'chosen', chosen, 'prev', mean(y));
end

%% סיכום
fprintf('\n--- XGBoost, nested CV (outer grouped 5-fold x %d repeats, inner grouped 3-fold) ---\n', nRep);
rowsOut = {};  vals = [];
for ds = 1:2
    r = res.(datasets{ds});
    rowsOut(end+1:end+2) = {[datasets{ds} ' tuned'], [datasets{ds} ' part-4 settings']}; %#ok<SAGROW>
    vals = [vals; mean(r.AUCt) std(r.AUCt) mean(r.PRt) r.prev mean(r.BALt); ...
                  mean(r.AUCd) std(r.AUCd) mean(r.PRd) r.prev mean(r.BALd)]; %#ok<AGROW>
end
disp(array2table(round(vals, 3), 'RowNames', rowsOut, ...
    'VariableNames', {'AUC_mean', 'AUC_sd', 'PR_AUC_mean', 'PR_AUC_chance', 'BalAcc_mean'}));
disp('PR_AUC_chance = share of burnt rows: a model with no skill gets about this PR-AUC.');

for ds = 1:2
    c = array2table(res.(datasets{ds}).chosen, 'VariableNames', {'depth', 'rate', 'trees'});
    g = groupcounts(c, {'depth', 'rate', 'trees'});
    fprintf('\nSettings chosen by the inner loop, %s (out of %d outer folds):\n', datasets{ds}, height(c));
    disp(sortrows(g, 'GroupCount', 'descend'));
end

figure('Name', 'Nested CV AUC');
boxplot([res.A_balanced_1to3.AUCd, res.A_balanced_1to3.AUCt, res.B_full_weighted.AUCd, res.B_full_weighted.AUCt], ...
        'Labels', {'A: part-4', 'A: tuned', 'B: part-4', 'B: tuned'});
yline(0.5, 'k--', 'chance'); ylabel('AUC (10 repeats)');
title('XGBoost: balanced 1:3 (A) vs full population with weights (B)'); grid on;
