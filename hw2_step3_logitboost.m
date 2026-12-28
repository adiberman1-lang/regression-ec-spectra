%% HW2 - חלק 3: מסווג Gradient Boosting (LogitBoost)
% מריץ קודם את חלק 1 (טעינה, איזון ופיצול), כדי ש-Xtrain, Ytrain, Xtest, Ytest
% יהיו זמינים ובדיוק אותה חלוקה כמו ב-AdaBoost (אותו rng).
hw2_step1_load_split;

%% 1. הלומד החלש: אותו עץ קטן כמו ב-AdaBoost
% כדי שההשוואה תהיה הוגנת, משתמשים באותם עצים: עד 5 פיצולים, עם פיצולים חלופיים
% (Surrogate) לשורות שאין להן CaCO3.
t = templateTree('MaxNumSplits', 5, 'Surrogate', 'on');

%% 2. אימון המודל
% 'LogitBoost' הוא Gradient Boosting לסיווג של שתי קבוצות.
% במקום לשנות משקלים לפי "נכון/לא נכון" (כמו AdaBoost), כל עץ חדש לומד את השארית:
% כמה ההסתברות שהמודל נותן עדיין רחוקה מהתווית האמיתית, לפי פונקציית log-loss.
% למה לא 'LSBoost' שמופיע גם הוא במטלה:
% LSBoost (Least Squares Boosting) הוא בוסטינג לרגרסיה: הוא חוזה מספר רציף
% (למשל ערך EC), ומקטין את ריבוע ההפרש בין החיזוי לערך האמיתי, כמו בעבודה 1.
% אצלנו Y הוא קטגוריה (0 = לא שרוף, 1 = שרוף), לא כמות. LSBoost היה מתייחס ל-0/1
% כמספרים, ומחזיר ערכים כמו 0.37 או 1.2 שאינם תשובה של "שרוף/לא שרוף".
% לכן ב-MATLAB הוא זמין רק ב-fitrensemble (רגרסיה) ולא ב-fitcensemble (סיווג).
% LogitBoost לעומת זאת חוזה הסתברות (בין 0 ל-1) שהדגימה שרופה, ומחליט לפיה.
% 'NumLearningCycles',100: 100 עצים, כמו ב-AdaBoost.
GradModel = fitcensemble(Xtrain, Ytrain, 'Method', 'LogitBoost', ...
    'Learners', t, 'NumLearningCycles', 100, 'PredictorNames', featNames);

%% 3. חיזוי על סט הבדיקה
% אותן 38 שורות שהמודל לא ראה באימון. predict מחזיר 0 או 1 לכל שורה.
YpredGrad = predict(GradModel, Xtest);

%% 4. מדדי הערכה (אותם מדדים כמו ב-AdaBoost)
% דיוק: איזה חלק מהדגימות סווג נכון
accGrad = mean(YpredGrad == Ytest);

% מטריצת בלבול: שורות = התווית האמיתית, עמודות = מה שהמודל ניחש.
% הסדר [0 1]: שורה/עמודה ראשונה = לא-שרוף, שנייה = שרוף
C = confusionmat(Ytest, YpredGrad, 'Order', [0 1]);
TN = C(1,1);  FP = C(1,2);     % לא-שרופות: נכון / סומנו בטעות כשרופות
FN = C(2,1);  TP = C(2,2);     % שרופות: הוחמצו / זוהו נכון

% דוח סיווג לכל קבוצה:
% precision: מתוך מה שהמודל קרא לו "שרוף", כמה באמת שרוף
% recall:    מתוך כל השרופות האמיתיות, כמה המודל מצא
% F1:        ממוצע הרמוני של השניים (גבוה רק כששניהם גבוהים)
prec = [TN/(TN+FN), TP/(TP+FP)];
rec  = [TN/(TN+FP), TP/(TP+FN)];
f1   = 2*prec.*rec ./ (prec + rec);
support = [TN+FP, TP+FN];                    % כמה דגימות אמיתיות יש בכל קבוצה
report = table(prec', rec', f1', support', ...
    'VariableNames', {'Precision', 'Recall', 'F1', 'Support'}, ...
    'RowNames', {'unburnt (0)', 'burnt (1)'});

% balanced accuracy: ממוצע ה-recall של שתי הקבוצות (rec = [לא-שרוף, שרוף]).
% מודל שלא למד כלום מקבל 0.5, מודל מושלם מקבל 1.
balAccGrad = mean(rec);

% הדפסת התוצאות. %.3f = מספר עם 3 ספרות אחרי הנקודה
fprintf('\n--- Gradient Boosting / LogitBoost (test set) ---\n');
fprintf('Accuracy: %.3f | Balanced accuracy: %.3f\n', accGrad, balAccGrad);

% מטריצת הבלבול כטבלה עם שמות: שורות = אמת (true), עמודות = ניחוש (pred)
disp('Confusion matrix (rows = true, columns = predicted; order: unburnt, burnt):');
disp(array2table(C, 'VariableNames', {'pred_unburnt', 'pred_burnt'}, ...
                    'RowNames', {'true_unburnt', 'true_burnt'}));

% דוח הסיווג: שורה לכל קבוצה, ו-Support = כמה דגימות יש באמת בקבוצה בבדיקה
disp('Classification report:');
disp(report);

%% 5. גרף: loss מול מספר העצים
% שני סוגי loss, כל אחד מחושב אחרי עץ 1, אחרי עצים 1-2, ... עד 100 ('cumulative'):
% שמאל: 'classiferror' - חלק הדגימות שסווגו לא נכון (כמו בגרף של AdaBoost, להשוואה).
% ימין: 'binodeviance' - ה-log-loss שהשיטה עצמה מנסה להקטין. הוא מתחשב גם בביטחון
%       של המודל: טעות "בטוחה" (הסתברות גבוהה לתשובה הלא נכונה) נענשת יותר מטעות "מהססת".
errTrain = loss(GradModel, Xtrain, Ytrain, 'Mode', 'cumulative', 'LossFun', 'classiferror');
errTest  = loss(GradModel, Xtest,  Ytest,  'Mode', 'cumulative', 'LossFun', 'classiferror');
devTrain = loss(GradModel, Xtrain, Ytrain, 'Mode', 'cumulative', 'LossFun', 'binodeviance');
devTest  = loss(GradModel, Xtest,  Ytest,  'Mode', 'cumulative', 'LossFun', 'binodeviance');

figure('Name', 'LogitBoost loss vs number of trees', 'Position', [100 100 1100 420]);
subplot(1, 2, 1);
plot(errTrain, 'LineWidth', 1.5); hold on;
plot(errTest,  'LineWidth', 1.5);
xlabel('Number of trees'); ylabel('Classification error');
legend({'Training', 'Test'}, 'Location', 'northeast');
title('LogitBoost: classification error'); grid on; box on;

subplot(1, 2, 2);
plot(devTrain, 'LineWidth', 1.5); hold on;
plot(devTest,  'LineWidth', 1.5);
xlabel('Number of trees'); ylabel('Binomial deviance (log-loss)');
legend({'Training', 'Test'}, 'Location', 'northeast');
title('LogitBoost: log-loss'); grid on; box on;

% מטריצת בלבול כגרף
figure('Name', 'LogitBoost confusion matrix');
confusionchart(categorical(Ytest, [0 1], {'unburnt', 'burnt'}), ...
               categorical(YpredGrad, [0 1], {'unburnt', 'burnt'}));
title(sprintf('LogitBoost, test set (accuracy %.2f)', accGrad));
