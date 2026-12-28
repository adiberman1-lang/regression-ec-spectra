%% HW2 - חלק 2: מסווג AdaBoost
% מריץ קודם את חלק 1 (טעינה, איזון ופיצול), כדי ש-Xtrain, Ytrain, Xtest, Ytest
% יהיו זמינים. חלק 1 מתחיל ב-clear, ולכן הוא חייב לרוץ ראשון.
hw2_step1_load_split;

%% 1. הלומד החלש: עץ החלטה קטן
% AdaBoost בונה הרבה עצים קטנים, אחד אחרי השני. כל עץ מוגבל ל-5 פיצולים לכל היותר
% (כמו בתבנית), כך שכל עץ לבד "חלש": הוא תופס רק חלק קטן מהתמונה.
% 'Surrogate','on': ל-21 שורות אין CaCO3. כשעץ מגיע לפיצול לפי CaCO3 ואין ערך,
% הוא משתמש במשתנה אחר שמפצל בצורה דומה (פיצול חלופי) במקום לעצור.
t = templateTree('MaxNumSplits', 5, 'Surrogate', 'on');

%% 2. אימון המודל
% fitcensemble בונה את האנסמבל. 'AdaBoostM1' הוא AdaBoost לשתי קבוצות (0/1).
% 'NumLearningCycles',100: בונים 100 עצים.
% 'PredictorNames': שמות המשתנים, כדי שגרפים וחשיבות משתנים יציגו אותם.
AdaModel = fitcensemble(Xtrain, Ytrain, 'Method', 'AdaBoostM1', ...
    'Learners', t, 'NumLearningCycles', 100, 'PredictorNames', featNames);

%% 3. חיזוי על סט הבדיקה
% המודל לא ראה את 38 השורות האלה באימון. הוא מקבל רק את הכימיה ומחזיר 0 או 1.
YpredAda = predict(AdaModel, Xtest);

%% 4. מדדי הערכה
% דיוק: איזה חלק מהדגימות סווג נכון
accAda = mean(YpredAda == Ytest);

% מטריצת בלבול: שורות = התווית האמיתית, עמודות = מה שהמודל ניחש.
% הסדר [0 1]: שורה/עמודה ראשונה = לא-שרוף, שנייה = שרוף
C = confusionmat(Ytest, YpredAda, 'Order', [0 1]);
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

% balanced accuracy: ממוצע ה-recall של שתי הקבוצות.
% rec הוא וקטור של שני מספרים: [recall של הלא-שרופות, recall של השרופות],
% ו-mean מחשב את הממוצע שלהם.
% למה צריך את המדד הזה: בבדיקה יש 28 לא-שרופות ורק 10 שרופות. מודל שעונה תמיד
% "לא שרוף" מקבל דיוק רגיל של 0.737, בלי למצוא אף שרופה. ב-balanced accuracy
% אותו מודל מקבל (1 + 0)/2 = 0.5, כמו ניחוש אקראי. כלומר, כל מודל שלא למד כלום
% מקבל 0.5, ורק מודל שמזהה טוב את שתי הקבוצות מתקרב ל-1.
balAccAda = mean(rec);

% הדפסת התוצאות לחלון הפקודות (ולקובץ הפלט בגיטהאב):
% \n יורד שורה. %.3f מדפיס מספר עם 3 ספרות אחרי הנקודה.
fprintf('\n--- AdaBoost (test set) ---\n');
fprintf('Accuracy: %.3f | Balanced accuracy: %.3f\n', accAda, balAccAda);

% מטריצת הבלבול C היא מערך 2x2 של מספרים. array2table הופך אותה לטבלה
% עם שמות לשורות ולעמודות, כדי שיהיה ברור מה כל מספר:
% שורות = התווית האמיתית (true), עמודות = מה שהמודל ניחש (pred).
% למשל המספר בשורה true_burnt ובעמודה pred_unburnt הוא מספר השרופות שהמודל פספס.
disp('Confusion matrix (rows = true, columns = predicted; order: unburnt, burnt):');
disp(array2table(C, 'VariableNames', {'pred_unburnt', 'pred_burnt'}, ...
                    'RowNames', {'true_unburnt', 'true_burnt'}));

% דוח הסיווג (הטבלה report שנבנתה למעלה): שורה לכל קבוצה,
% עם precision, recall, F1, ו-Support (כמה דגימות יש באמת בקבוצה הזו בבדיקה)
disp('Classification report:');
disp(report);

%% 5. גרף: שגיאה מול מספר הלומדים
% loss עם 'mode','cumulative' מחשב את השגיאה אחרי עץ 1, אחרי עצים 1-2, אחרי 1-3 ...
% עד 100. 'classiferror' = חלק הדגימות שסווגו לא נכון.
% מציירים גם את שגיאת הבדיקה, כדי לראות אם עצים נוספים עוזרים גם לדגימות חדשות.
errTrain = loss(AdaModel, Xtrain, Ytrain, 'Mode', 'cumulative', 'LossFun', 'classiferror');
errTest  = loss(AdaModel, Xtest,  Ytest,  'Mode', 'cumulative', 'LossFun', 'classiferror');

figure('Name', 'AdaBoost error vs number of learners');
plot(errTrain, 'LineWidth', 1.5); hold on;
plot(errTest,  'LineWidth', 1.5);
xlabel('Number of learners (trees)');
ylabel('Classification error');
legend({'Training error', 'Test error'}, 'Location', 'northeast');
title('AdaBoostM1: error vs number of learners');
grid on; box on;

% מטריצת בלבול כגרף
figure('Name', 'AdaBoost confusion matrix');
confusionchart(categorical(Ytest, [0 1], {'unburnt', 'burnt'}), ...
               categorical(YpredAda, [0 1], {'unburnt', 'burnt'}));
title(sprintf('AdaBoostM1, test set (accuracy %.2f)', accAda));
