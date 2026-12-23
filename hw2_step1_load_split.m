%% HW2 - Ensemble methods (AdaBoost, Gradient Boosting, XGBoost)
% סיווג קרקע שרופה מול לא-שרופה לפי כימיה של LUCAS (2015 + 2018)
% חלק 1: טעינת הנתונים, המרת התוויות למספרים, איזון 1:3 ופיצול 70/30

% ניקוי: מוחק משתנים, מנקה את חלון הפקודות וסוגר גרפים
clear; clc; close all;
% קובע את נקודת ההתחלה של מחולל המספרים האקראיים (כמו בתבנית),
% כדי שהבחירה האקראית של הלא-שרופות והפיצול ייצאו זהים בכל הרצה
rng(123);

%% 1. טעינת הנתונים
% הקובץ מכיל את כל נקודות LUCAS בארצות הים התיכון, בחורש/יער (C) ובשיחייה (D),
% משני הסקרים (2015 ו-2018): שורה לכל נקודה בכל שנה
dataFile = 'LUCAS_burnt_classification.xlsx';
T = readtable(dataFile, 'Sheet', 'data');

% שמונת המשתנים הכימיים שישמשו כמנבאים (X). היחידות כתובות בשם העמודה
featNames = {'pH_H2O', 'pH_CaCl2', 'EC_mS_per_m', 'OC_g_per_kg', ...
             'CaCO3_g_per_kg', 'N_g_per_kg', 'P_mg_per_kg', 'K_mg_per_kg'};

%% 2. המרת התוויות למספרים
% בעמודה Group התווית כתובה כטקסט: 'burnt' או 'unburnt'.
% המודלים צריכים מספרים, ולכן: שרוף = 1, לא-שרוף = 0
y_all = double(strcmp(T.Group, 'burnt'));
fprintf('Full population: %d rows, %d burnt, %d unburnt\n', ...
        height(T), sum(y_all == 1), sum(y_all == 0));

%% 3. איזון: כל השרופות ועוד 3 לא-שרופות לכל שרופה
% באוכלוסייה יש בערך שרופה אחת לכל 160 לא-שרופות. מודל שעונה תמיד "לא שרוף"
% היה מקבל דיוק של 99%. לכן לוקחים את כל השרופות ובוחרים באקראי לא-שרופות ביחס 1:3.
burntRows = find(y_all == 1);

% נקודה שסומנה שרופה בשנה אחת מופיעה לפעמים גם בשנה השנייה כלא-שרופה
% (אותו מקום, לפני השריפה או אחריה). את השורות האלה לא בוחרים כלא-שרופות,
% כדי שאותו מקום לא יופיע עם שתי תוויות שונות.
burntPoints  = unique(T.POINTID(burntRows));
unburntRows  = find(y_all == 0 & ~ismember(T.POINTID, burntPoints));

ratio  = 3;
nPick  = ratio * numel(burntRows);
pick   = unburntRows(randperm(numel(unburntRows), nPick));
sel    = [burntRows; pick];

% טבלת העבודה: רק השורות שנבחרו
D = T(sel, :);
X = D{:, featNames};
y = y_all(sel);
fprintf('Balanced dataset: %d rows (%d burnt, %d unburnt)\n', ...
        numel(y), sum(y == 1), sum(y == 0));

%% 4. פיצול 70% אימון / 30% בדיקה בעזרת cvpartition
% אותה נקודה (POINTID) יכולה להופיע פעמיים, פעם לכל שנה. אם שורה אחת שלה
% תהיה באימון והשנייה בבדיקה, המודל "יכיר" את המקום מראש והבדיקה תהיה אופטימית.
% לכן מפצלים לפי נקודה ולא לפי שורה: כל השורות של נקודה נכנסות לאותו צד.
[G, pointID] = findgroups(D.POINTID);        % מספר קבוצה לכל שורה, קבוצה = נקודה
yPoint = splitapply(@max, y, G);             % תווית לכל נקודה (שרופה אם שורה אחת שלה שרופה)

% cvpartition עם וקטור תוויות מבצע חלוקה מרובדת (stratified):
% היחס בין שרופות ללא-שרופות נשמר גם באימון וגם בבדיקה
cv = cvpartition(yPoint, 'HoldOut', 0.3);
trainPoint = training(cv);                   % לכל נקודה: true אם היא באימון
isTrain = trainPoint(G);                     % מעבירים מנקודות לשורות
isTest  = ~isTrain;

Xtrain = X(isTrain, :);   Ytrain = y(isTrain);
Xtest  = X(isTest,  :);   Ytest  = y(isTest);

%% 5. בדיקה
% מספר השורות והשרופות בכל צד, וודוא שאין נקודה שנמצאת גם באימון וגם בבדיקה
fprintf('Train: %d rows (%d burnt, %d unburnt)\n', numel(Ytrain), sum(Ytrain == 1), sum(Ytrain == 0));
fprintf('Test:  %d rows (%d burnt, %d unburnt)\n', numel(Ytest),  sum(Ytest == 1),  sum(Ytest == 0));
overlap = intersect(D.POINTID(isTrain), D.POINTID(isTest));
fprintf('Points in both train and test: %d\n', numel(overlap));

% ערכים חסרים לכל משתנה. CaCO3 לא נמדד ב-2018 בחלק מהקרקעות החומציות.
% עצי החלטה ו-XGBoost יודעים לעבוד עם ערכים חסרים, ולכן לא ממלאים אותם.
disp('Missing values per predictor (balanced dataset):');
disp(array2table(sum(isnan(X)), 'VariableNames', featNames));

% סיכום קצר של כל משתנה לפי קבוצה (חציון), כדי לראות הבדלים לפני המודלים
med = [median(X(y == 0, :), 'omitnan'); median(X(y == 1, :), 'omitnan')];
disp('Median of each predictor (row 1 = unburnt, row 2 = burnt):');
disp(array2table(med, 'VariableNames', featNames, 'RowNames', {'unburnt', 'burnt'}));
