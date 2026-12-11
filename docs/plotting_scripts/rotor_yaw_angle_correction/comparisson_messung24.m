%% Plot the uncorrected torsion time-series from the Messung24 dataset
clear; clc; close all;

START_FRAME = 1;      % 1-based indexing in MATLAB (Python 0 -> MATLAB 1)
END_FRAME   = 25000;

base_woyawcorr = fullfile('Messung24', 'woVicPy_woYawCorr', 'Torsion');
base_wyawcorr  = fullfile('Messung24', 'woVicPy_wYawCorr', 'Torsion');
base_list      = {base_woyawcorr, base_wyawcorr};

fig = figure;
tl = tiledlayout(fig, 2, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
ax  = nexttile(tl, 1);
ax1 = nexttile(tl, 2);
hold(ax, 'on');

yaw_angle_file = fullfile('Messung24', 'Messung24_yaw.mat');
yaw_struct = load(yaw_angle_file);
yaw_angle_data = double(yaw_struct.yaw_wea(:));
yaw_angle_data = yaw_angle_data - yaw_angle_data(1);

for base_idx = 1:numel(base_list)
    base = base_list{base_idx};
    paths = dir(fullfile(base, 'Tor_*'));
    paths = paths([paths.isdir]); % Keep matching directories

    assert(~isempty(paths), 'No Tor_* directories found in %s', base);

    names = 0:(numel(paths) - 1);

    % ---------------------------------------------------------------------
    % blender_data = readSemicolonCSV(fullfile('sandbox', 'BLENDER Blade BLADE_A_1.csv'));
    real_angle = []; % blender_data.(" Winkel") - blender_data.(" Winkel")(1);
    % ---------------------------------------------------------------------

    diff_list = {};
    point_pair_diff_list = [];
    angles = [];

    for i = 1:numel(paths)
        folder_i = fullfile(paths(i).folder, paths(i).name);
        if base_idx == 1
            file_1 = fullfile(folder_i, 'Blade_0_AOI_2_P1.csv');
            file_2 = fullfile(folder_i, 'Blade_0_AOI_2_P2.csv');
        else
            file_1 = fullfile(folder_i, 'Blade_0_AOI_2_P1.csv');
            file_2 = fullfile(folder_i, 'Blade_0_AOI_2_P2.csv');
        end

        df1 = readSemicolonCSV(file_1);
        df2 = readSemicolonCSV(file_2);

        sigma_1 = df1.('sigma [pixel]');
        sigma_2 = df2.('sigma [pixel]');
        disp(file_1);

        offset1 = [df1.('X [mm]'), df1.('Y [mm]'), df1.('Z [mm]')];
        offset2 = [df2.('X [mm]'), df2.('Y [mm]'), df2.('Z [mm]')];

        change1 = [df1.('U [mm]'), df1.('V [mm]'), df1.('W [mm]')];
        change2 = [df2.('U [mm]'), df2.('V [mm]'), df2.('W [mm]')];

        points1 = offset1 + change1;
        points2 = offset2 + change2;

        diff = points1 - points2;

        bad_sigmas = (sigma_1 < 0) | (sigma_2 < 0);

        distance = vecnorm(diff, 2, 2);

        angle = asind(diff(:, 1) ./ distance); % Degrees directly (equivalent to rad2deg(asin(...)))
        angle = angle - angle(1);

        if isempty(real_angle)
            real_angle = zeros(numel(sigma_1), 1);
        end

        angle_for_diff = angle;
        angle_for_diff(bad_sigmas) = 0;

        if numel(angle_for_diff) == numel(real_angle)
            angle_diff = angle_for_diff - real_angle;
            angle_diff(bad_sigmas) = NaN;
            diff_list{end + 1} = angle_diff; %#ok<AGROW>
        end

        other_diff = vecnorm(diff(:, 1:3), 2, 2);
        other_diff_relativ = ((other_diff - other_diff(1)) .* 1000) ./ other_diff(1);
        other_diff_relativ(bad_sigmas) = 0;
        other_diff_relativ(bad_sigmas) = max(other_diff_relativ);
        point_pair_diff_list(end + 1, :) = other_diff_relativ.'; %#ok<AGROW>

        angle_clean = angle;
        angle_clean(bad_sigmas) = NaN;
        angles(end + 1, :) = angle_clean.'; %#ok<AGROW>
    end

    if ~isempty(diff_list)
        for i = 1:numel(diff_list)
            abs_d = abs(diff_list{i});
            fprintf('%d : Mean: %g  Sdt: %g  Max: %g\n', ...
                names(i), ...
                mean(abs_d, 'omitnan'), ...
                std(abs_d, 0, 'omitnan'), ...
                max(abs_d, [], 'omitnan'));
        end
    end

    mean_point_pair_diff = mean(abs(point_pair_diff_list), 2, 'omitnan');

    sorted_means = sort(mean_point_pair_diff);
    better_half = sorted_means(floor(numel(mean_point_pair_diff) / 2) + 1);
    good_values = find(mean_point_pair_diff < better_half);

    angle_mean = mean(angles(good_values, :), 1, 'omitnan');

    if base_idx == 1
        plot(ax, angle_mean);
    else
        plot(ax, angle_mean);
    end
end

ylabel(ax, 'Average Torsion [°]');
grid(ax, 'on');
xlim(ax, [START_FRAME, END_FRAME]);
legend(ax, {'w/o Yaw Correction', 'w/ Yaw Correction'}, 'Location', 'southwest');

plot(ax1, yaw_angle_data);
xlabel(ax1, 'Frame No.');
ylabel(ax1, 'Yaw Angle Offset [°]');
grid(ax1, 'on');
xlim(ax1, [START_FRAME, END_FRAME]);
ylim(ax1, [START_FRAME, max([yaw_angle_data; START_FRAME + 1])]);

% Align y-labels across stacked tiles
ax.YLabel.Units = 'normalized';
ax1.YLabel.Units = 'normalized';
min_x = min(ax.YLabel.Position(1), ax1.YLabel.Position(1));
ax.YLabel.Position(1) = min_x;
ax1.YLabel.Position(1) = min_x;

out_dir = fullfile('..', '..', 'graphics');
if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end
exportgraphics(fig, fullfile(out_dir, 'yaw_messung24.pdf'), ...
    'ContentType', 'vector', ...
    'BackgroundColor', 'none');

%% Local helper function to read ';' CSV with ',' decimals and skip row 1
function tbl = readSemicolonCSV(filepath)
    raw_lines = readlines(filepath, 'EmptyLineRule', 'skip');
    if numel(raw_lines) < 3
        error('File has too few rows: %s', filepath);
    end

    temp_csv = [tempname '.csv'];
    cleanup_obj = onCleanup(@() deleteIfExists(temp_csv));
    writelines(raw_lines(2:end), temp_csv);

    opts = detectImportOptions(temp_csv, ...
        'Delimiter', ';', ...
        'DecimalSeparator', ',', ...
        'VariableNamingRule', 'preserve');

    tbl = readtable(temp_csv, opts);
    tbl.Properties.VariableNames = strtrim(tbl.Properties.VariableNames);
end

function deleteIfExists(filepath)
    if exist(filepath, 'file') == 2
        delete(filepath);
    end
end