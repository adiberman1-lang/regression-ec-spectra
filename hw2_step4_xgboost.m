%% HW2 - חלק 4: XGBoost דרך חיבור MATLAB-Python
% מריץ קודם את חלק 1, כדי לקבל בדיוק אותה חלוקה לאימון ובדיקה (אותו rng)
% כמו ב-AdaBoost וב-LogitBoost.
hw2_step1_load_split;

%% 1. חיבור MATLAB ל-Python
% pyenv קובע איזה Python ‏MATLAB מפעיל. בגיטהאב, ה-workflow מתקין Python עם xgboost
% ושומר את המיקום שלו במשתנה הסביבה PYTHON_EXE. במחשב שלך אפשר לכתוב במקום זה
% pyenv('Version', 'C:\...\python.exe') עם הנתיב ל-Python שבו התקנת xgboost.
% 'OutOfProcess': ‏Python רץ כתהליך נפרד, וזה מונע התנגשויות בין ספריות של MATLAB ושל Python.
pyExe = getenv('PYTHON_EXE');
if ~isempty(pyExe) && pyenv().Status == "NotLoaded"
    pyenv('Version', pyExe, 'ExecutionMode', 'OutOfProcess');
end
pe = pyenv;                                   % מציג איזה Python בשימוש
fprintf('Python: %s (version %s)\n', pe.Executable, pe.Version);

%% 2. המרת המטריצות של MATLAB למערכי NumPy
% XGBoost הוא ספרייה של Python, והוא מקבל את הנתונים כמערכי NumPy.
% py.numpy.array ממיר מטריצה של MATLAB למערך NumPy. ערכים חסרים (NaN ב-CaCO3)
% עוברים כ-NaN, ו-XGBoost מטפל בהם בעצמו: בכל פיצול הוא לומד לאיזה צד לשלוח חסרים.
Xtrain_py = py.numpy.array(Xtrain);
Ytrain_py = py.numpy.array(Ytrain);
Xtest_py  = py.numpy.array(Xtest);

%% 3. הגדרת המודל
% py.importlib.import_module טוען את הספרייה xgboost לתוך MATLAB.
xgb = py.importlib.import_module('xgboost');
fprintf('xgboost version: %s\n', string(py.getattr(xgb, '__version__')));

% XGBClassifier עם פרמטרים. שלושה תיקונים לעומת קוד ההתחלה שבמטלה:
% 1. שמות הפרמטרים באותיות קטנות (max_depth ולא Max_depth). ב-Python יש הבדל
%    בין אותיות גדולות לקטנות, ושם שגוי פשוט לא מופעל.
% 2. 'binary:logistic' במקום 'multi:softprob', כי יש לנו שתי קבוצות ולא שלוש.
% 3. התוויות שלנו כבר 0 ו-1, כמו ש-XGBoost דורש (בקוד ההתחלה היו 1, 2, 3).
% int32(...) הופך את המספר למספר שלם של Python.
%   max_depth=3        : עומק מקסימלי של כל עץ (3 רמות של פיצולים)
%   learning_rate=0.1  : כל עץ מוסיף רק 10% מהתיקון שלו (צעדים קטנים, פחות התאמת יתר)
%   n_estimators=100   : 100 עצים, כמו בשתי השיטות הקודמות
%   random_state=123   : לשחזוריות
xgbModel = xgb.XGBClassifier( ...
    max_depth     = int32(3), ...
    learning_rate = 0.1, ...
    n_estimators  = int32(100), ...
    objective     = 'binary:logistic', ...
    eval_metric   = 'logloss', ...
    random_state  = int32(123));

%% 4. אימון
xgbModel.fit(Xtrain_py, Ytrain_py);

%% 5. חיזוי על נתוני הבדיקה של MATLAB
% predict_proba מחזיר לכל שורה שתי הסתברויות: [P(לא שרוף), P(שרוף)].
% double ממיר את מערך ה-NumPy בחזרה למטריצה של MATLAB.
% max לאורך כל שורה בוחר את הקבוצה עם ההסתברות הגבוהה יותר. idx הוא 1 או 2,
% ולכן מפחיתים 1 כדי לקבל 0 (לא שרוף) או 1 (שרוף), כמו Ytest.
pred_proba = double(xgbModel.predict_proba(Xtest_py));
[~, idx]   = max(pred_proba, [], 2);
YpredXGB   = idx - 1;

%% 6. מדדי הערכה (אותם מדדים כמו בחלקים 2 ו-3)
accXGB = mean(YpredXGB == Ytest);           % דיוק

C = confusionmat(Ytest, YpredXGB, 'Order', [0 1]);
TN = C(1,1);  FP = C(1,2);
FN = C(2,1);  TP = C(2,2);
prec = [TN/(TN+FN), TP/(TP+FP)];
rec  = [TN/(TN+FP), TP/(TP+FN)];
f1   = 2*prec.*rec ./ (prec + rec);
support = [TN+FP, TP+FN];
report = table(prec', rec', f1', support', ...
    'VariableNames', {'Precision', 'Recall', 'F1', 'Support'}, ...
    'RowNames', {'unburnt (0)', 'burnt (1)'});
balAccXGB = mean(rec);                      % balanced accuracy

fprintf('\n--- XGBoost (test set) ---\n');
fprintf('Accuracy: %.3f | Balanced accuracy: %.3f\n', accXGB, balAccXGB);
disp('Confusion matrix (rows = true, columns = predicted; order: unburnt, burnt):');
disp(array2table(C, 'VariableNames', {'pred_unburnt', 'pred_burnt'}, ...
                    'RowNames', {'true_unburnt', 'true_burnt'}));
disp('Classification report:');
disp(report);

%% 7. חשיבות המשתנים (feature importance)
% feature_importances_ נותן לכל משתנה מספר אחד: כמה הוא תרם לשיפור המודל
% בכל הפיצולים שבהם הוא שימש (ברירת המחדל: "gain", כמה ה-log-loss ירד בזכותו).
% הסכום של כל החשיבויות הוא 1, כך שאפשר לקרוא אותן כחלק יחסי.
imp = double(xgbModel.feature_importances_);
[impSorted, order] = sort(imp, 'descend');
disp('Feature importance (XGBoost, gain-based, sums to 1):');
disp(array2table(impSorted, 'VariableNames', featNames(order)));

figure('Name', 'XGBoost feature importance');
barh(impSorted(end:-1:1));                  % הפוך, כדי שהחשוב ביותר יהיה למעלה
set(gca, 'YTick', 1:numel(featNames), 'YTickLabel', strrep(featNames(order(end:-1:1)), '_', '\_'));
xlabel('Importance (gain, share of total)');
title('XGBoost: feature importance');
grid on; box on;

% מטריצת בלבול כגרף
figure('Name', 'XGBoost confusion matrix');
confusionchart(categorical(Ytest, [0 1], {'unburnt', 'burnt'}), ...
               categorical(YpredXGB, [0 1], {'unburnt', 'burnt'}));
title(sprintf('XGBoost, test set (accuracy %.2f)', accXGB));
