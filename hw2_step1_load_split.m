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

% שבעת המשתנים הכימיים שישמשו כמנבאים (X). היחידות כתובות בשם העמודה.
% הזרחן (P_mg_per_kg) הוצא: ב-2018 רוב ערכי P מתחת לסף הגילוי (62% מהלא-שרופות,
% לעומת 19% ב-2015), ולכן P מבדיל בעיקר בין שנות הסקר ולא בין שרוף ללא-שרוף (ראו דיון).
featNames = {'pH_H2O', 'pH_CaCl2', 'EC_mS_per_m', 'OC_g_per_kg', ...
             'CaCO3_g_per_kg', 'N_g_per_kg', 'K_mg_per_kg'};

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

% נקודה שסומנה שרופה בשנה אחת מופיעה לפעמים גם בשנה השנייה כלא-שרופה.
% אלה נקודות ההשוואה הטובות ביותר: אותו מקום, אותה קרקע ואותו אקלים,
% וההבדל ביניהן הוא כמעט רק השריפה. לכן כל השורות הלא-שרופות שלהן נכנסות:
%   לא-שרופה ב-2015 ושרופה ב-2018 (14 נקודות): הדגימה נלקחה לפני השריפה.
%   שרופה ב-2015 ולא-שרופה ב-2018 (11 נקודות): הדגימה נלקחה אחרי השריפה,
%   והסוקר כבר לא סימן שריפה. נכנסות כלא-שרופות, אבל התווית פחות בטוחה (ראו דיון).
burntPoints = unique(T.POINTID(burntRows));
pairRows    = find(y_all == 0 &  ismember(T.POINTID, burntPoints));   % השורות הלא-שרופות של נקודות שרופות
otherRows   = find(y_all == 0 & ~ismember(T.POINTID, burntPoints));   % כל שאר הלא-שרופות

% יחס 1:3: סך הכול 3 לא-שרופות לכל שרופה. שורות הזוגות נספרות בתוכן,
% והשאר מוגרלות מתוך הלא-שרופות האחרות
ratio  = 3;
nPick  = ratio * numel(burntRows) - numel(pairRows);
pick   = otherRows(randperm(numel(otherRows), nPick));
sel    = [burntRows; pairRows; pick];
fprintf('Unburnt rows: %d from burnt points (same place, other year) + %d random\n', ...
        numel(pairRows), nPick);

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
% תווית לכל נקודה: שרופה אם לפחות שורה אחת שלה שרופה (max של 0 ו-1).
% משמשת רק כדי שהחלוקה המרובדת תפזר את הנקודות השרופות בין שני הצדדים.
% התווית של כל שורה (y) לא משתנה.
yPoint = splitapply(@max, y, G);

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
