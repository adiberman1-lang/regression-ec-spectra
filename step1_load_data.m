% Exercise: Linear vs Ridge vs Lasso vs Elastic Net in MATLAB
% Real data: soil reflectance spectra (X) -> soil EC (Y), Eshtaol samples
%
% Each block below starts with the line from the homework template
% (marked "% TEMPLATE:") followed by the version used for our data.

%% 1. Setup and Data Loading
clear; clc; close all;

% TEMPLATE: rng(123); % for reproducibility
rng(123); % for reproducibility

% File names (keep both Excel files in the same folder as this script)
specFile = 'burn_green_combined.xlsx';     % reflectance spectra
soilFile = 'eshtal_soil_analysis.xlsx';    % pH & EC

% ---------------------------------------------------------------
% TEMPLATE: N = 100;  % number of samples
% TEMPLATE: p = 5;    % number of predictors
% Here N and p are not chosen - they come from the data:
%   N = 20   samples  (5 burnt + 5 green sites x 2 depths)
%   p = 1951 predictors (one reflectance value per wavelength, 450-2400 nm)
% They are computed below, after the data is loaded.

% ---------------------------------------------------------------
% TEMPLATE: X = randn(N, p);
% TEMPLATE: X(:, 2) = X(:, 1) + randn(N, 1) * 0.1;   % introduce correlation
% Our X = measured reflectance. No need to create correlation artificially:
% neighbouring wavelengths are already almost perfectly correlated.
T  = readtable(specFile, 'Sheet', 'SG21_spectra');
wl = T.Wavelength;                     % [1951 x 1] wavelength (nm) - names of the predictors
R  = T{:, 2:end};                      % [1951 x 20] in the file: rows = wavelengths, cols = samples
sampleID = T.Properties.VariableNames(2:end)';   % {'b1a','b1b',...,'g5b'}

X = R';                                % [20 x 1951] rows = samples, cols = wavelengths

[N, p] = size(X);                      % N = number of samples, p = number of predictors

% ---------------------------------------------------------------
% TEMPLATE: true_beta = [1; 2; 0; -3; 0];
% Real data -> the true coefficients are unknown.
% Models will be compared only by their prediction error (test MSE).

% ---------------------------------------------------------------
% TEMPLATE: Y = X * true_beta + randn(N, 1) * 0.5;
% Our Y = measured EC (uS), sheet "pH & EC", rows 5-24, column F
C       = readcell(soilFile, 'Sheet', 'pH & EC', 'Range', 'A5:F24');
ecNames = C(:, 1);                     % {'B1a','B1b',...,'G5b'}
EC      = cell2mat(C(:, 6));

% Put Y in the same sample order as the rows of X (match by name)
[found, idx] = ismember(lower(sampleID), lower(ecNames));
assert(all(found), 'Some spectra have no matching EC value.');
Y = EC(idx);                           % [20 x 1]

% Labels used later (groups, sites, depths)
group = upper(cellfun(@(s) s(1),   sampleID, 'UniformOutput', false)); % 'B' / 'G'
site  = upper(cellfun(@(s) s(1:2), sampleID, 'UniformOutput', false)); % 'B1' ... 'G5'
depth = cellfun(@(s) s(end), sampleID, 'UniformOutput', false);        % 'a' = 0-5 cm, 'b' = 5-10 cm

% ---------------------------------------------------------------
% TEMPLATE: X = zscore(X);
% Standardize the predictor variables.
% Note: kept here to follow the template and for exploring the data.
% In the leave-one-out step the mean and std will be recomputed from the
% 19 training samples only, so the left-out sample does not leak in.
Xz = zscore(X);

% ---------------------------------------------------------------
% TEMPLATE: X_int = [ones(N, 1), X];
% Add an intercept term (a column of ones) for the linear model
X_int = [ones(N, 1), Xz];              % [20 x 1952]

%% Check what was loaded
fprintf('N = %d samples, p = %d predictors (wavelengths %d-%d nm)\n', ...
        N, p, wl(1), wl(end));
fprintf('EC range: %.0f - %.0f uS\n', min(Y), max(Y));
disp(table(sampleID, group, site, depth, Y, ...
     'VariableNames', {'Sample','Group','Site','Depth','EC_uS'}));

%% Show the link between X and Y: each spectrum (row of X) belongs to one EC value
% Table: EC next to the reflectance at a few wavelengths
showWl = [450 1000 1400 1900 2200 2400];
[~, cols] = ismember(showWl, wl);
[~, order] = sort(Y, 'descend');
R_show = array2table(X(order, cols), 'VariableNames', ...
         compose('R%d', showWl));
disp([table(sampleID(order), Y(order), 'VariableNames', {'Sample','EC_uS'}), R_show]);

% Plot: all 20 spectra, coloured by EC (light = low EC, dark = high EC)
figure('Name', 'Spectra coloured by EC');  hold on;
cmap = interp1([0 1/3 2/3 1], [132 185 243; 51 140 237; 27 100 190; 14 61 126]/255, ...
               linspace(0, 1, 256));
cIdx = round(1 + 255 * (Y - min(Y)) / (max(Y) - min(Y)));
isBurn = strcmp(group, 'B');
for i = 1:N
    if isBurn(i), ls = '-'; else, ls = '--'; end
    plot(wl, X(i, :), ls, 'Color', cmap(cIdx(i), :), 'LineWidth', 1.4);
end
colormap(cmap);  caxis([min(Y) max(Y)]);
cb = colorbar;  cb.Label.String = 'EC (\muS)';
xlabel('Wavelength (nm)');  ylabel('Reflectance');
title('Each spectrum (row of X) coloured by its EC (Y)  -  solid = burnt, dashed = green');
box on;  grid on;
