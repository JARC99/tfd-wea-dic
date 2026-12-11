%% Reset workspace and close figures
clear; clc; close all;

START_FRAME = 10;
END_FRAME = 25000;
STEP = 1;

% 1. Prompt the user to select the folder containing the CSV files
folder_path = uigetdir('', 'Select Folder Containing CSV Files');

if isequal(folder_path, 0)
    disp('No folder selected. Exiting.');
    return;
end

disp(['Selected folder: ' folder_path]);

% Find all CSV files in the chosen directory
csv_files = dir(fullfile(folder_path, '*.csv'));

if isempty(csv_files)
    disp('No CSV files found in the selected folder.');
    return;
end

disp('Files found in folder:');
for i = 1:numel(csv_files)
    fprintf('  %d: %s\n', i, csv_files(i).name);
end

% Set up 3D plot
figure;
ax = axes;
hold(ax, 'on');
view(ax, 3);

plotted_count = 0;

colors = [
    0.0000, 0.4470, 0.7410; % tab:blue
    0.8500, 0.3250, 0.0980; % tab:orange
    0.4660, 0.6740, 0.1880; % tab:green
    0.6350, 0.0780, 0.1840; % tab:red
    0.4940, 0.1840, 0.5560; % tab:purple
    0.4500, 0.3000, 0.1800; % tab:brown
    0.8900, 0.4660, 0.7600; % tab:pink
    0.5000, 0.5000, 0.1200  % tab:olive
];

% 2. Loop through selected CSV file (3rd file if available)
if numel(csv_files) >= 3
    selected_files = csv_files(3);
else
    selected_files = csv_files;
end

for k = 1:numel(selected_files)
    file_full_path = fullfile(selected_files(k).folder, selected_files(k).name);
    fprintf('\nProcessing: %s\n', selected_files(k).name);

    try
        % Read all lines, skip row 1, and parse with ';' delimiter and ',' decimal
        raw_lines = readlines(file_full_path, 'EmptyLineRule', 'skip');
        if numel(raw_lines) < 3
            warning('File has too few rows: %s', selected_files(k).name);
            continue;
        end

        temp_csv = [tempname '.csv'];
        writelines(raw_lines(2:end), temp_csv);

        opts = detectImportOptions(temp_csv, ...
            'Delimiter', ';', ...
            'DecimalSeparator', ',', ...
            'VariableNamingRule', 'preserve');

        df_w_pitch = readtable(temp_csv, opts);
        delete(temp_csv);

        % Trim whitespace from variable names
        trimmed_names = strtrim(df_w_pitch.Properties.VariableNames);
        df_w_pitch.Properties.VariableNames = trimmed_names;
        fprintf('  Initial rows: %d\n', height(df_w_pitch));

        % Identify all sigma columns available in the file
        sigma_mask = contains(lower(trimmed_names), 'sigma');
        sigma_cols = trimmed_names(sigma_mask);

        % Filter out rows where any sigma value is less than 0
        for s = 1:numel(sigma_cols)
            sc = sigma_cols{s};
            col_data = df_w_pitch.(sc);
            if isnumeric(col_data)
                df_w_pitch = df_w_pitch(col_data >= 0 | isnan(col_data), :);
            end
        end
        fprintf('  Rows after sigma filter (%d sigma cols): %d\n', numel(sigma_cols), height(df_w_pitch));

        % Required columns for summation and plotting
        req_cols = {'X [mm]', 'Y [mm]', 'Z [mm]', 'U [mm]', 'V [mm]', 'W [mm]'};
        missing_cols = req_cols(~ismember(req_cols, df_w_pitch.Properties.VariableNames));

        if ~isempty(missing_cols)
            fprintf('  Missing required columns: %s\n', strjoin(missing_cols, ', '));
            continue;
        end

        % Ensure required columns are numeric (in case comma decimals were read as text)
        for c = 1:numel(req_cols)
            col_name = req_cols{c};
            if ~isnumeric(df_w_pitch.(col_name))
                df_w_pitch.(col_name) = str2double(strrep(string(df_w_pitch.(col_name)), ',', '.'));
            end
        end

        % Remove rows with NaN in required columns
        req_data = df_w_pitch{:, req_cols};
        valid_rows = all(~isnan(req_data), 2);
        df_clean = df_w_pitch(valid_rows, :);
        fprintf('  Valid numeric rows: %d\n', height(df_clean));

        if ~isempty(df_clean)
            % Sum the columns and convert mm -> m
            x_summed = (df_clean.('X [mm]') + df_clean.('U [mm]')) ./ 1000;
            y_summed = (df_clean.('Y [mm]') + df_clean.('V [mm]')) ./ 1000;
            z_summed = (df_clean.('Z [mm]') + df_clean.('W [mm]')) ./ 1000;

            % Build index vector safely
            idx = START_FRAME:STEP:END_FRAME;
            idx = idx(idx >= 1 & idx <= numel(x_summed));
            fprintf('  Sliced frame indices count: %d\n', numel(idx));

            if isempty(idx)
                warning('Slice index is empty. Check START_FRAME, END_FRAME, and STEP.');
                continue;
            end

            color_idx = mod(k - 1, size(colors, 1)) + 1;

            plot3(ax, ...
                x_summed(idx), ...
                y_summed(idx), ...
                z_summed(idx), ...
                'LineStyle', '-', ...
                'LineWidth', 1.2, ...
                'Marker', 'o', ...
                'MarkerSize', 6, ...
                'Color', colors(color_idx, :), ...
                'DisplayName', selected_files(k).name);

            fprintf('  Plotted x range: [%.3f, %.3f], y range: [%.3f, %.3f], z range: [%.3f, %.3f]\n', ...
                min(x_summed(idx)), max(x_summed(idx)), ...
                min(y_summed(idx)), max(y_summed(idx)), ...
                min(z_summed(idx)), max(z_summed(idx)));

            plotted_count = plotted_count + 1;
        end

    catch ME
        fprintf('Error processing %s: %s\n', selected_files(k).name, ME.message);
    end
end

if plotted_count == 0
    disp('Warning: No valid data points were found to plot.');
else
    xlim(ax, [-10, 15]);
    ylim(ax, [-80, 80]);
    xlabel(ax, 'x [m]', 'FontSize', 12);
    ylabel(ax, 'y [m]', 'FontSize', 12);
    zlabel(ax, 'z [m]', 'FontSize', 12);
    grid(ax, 'on');
    % legend(ax, 'Location', 'northeastoutside');
end