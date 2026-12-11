%% SYNTHETIC: Torsion & Uncertainty Comparison (Blender Gier)
clear; clc; close all;

PLOT_SCALE_FACTOR = 1.5;

START_FRAME = 1;    % 1-based indexing in MATLAB (Python 0 -> MATLAB 1)
END_FRAME   = 866;  % Python 0:865+1 (866 elements) -> MATLAB 1:866

base_woyawcorr = fullfile('Blender_Gier', 'Torsion_woYawCorr');
base_wyawcorr  = fullfile('Blender_Gier', 'Torsion_wYawCorr');
base_wyawcorr  = fullfile('Blender_Gier', 'Torsion_wAoI1YawCorr'); % Kept literal override from Python

% base_woyawcorr = fullfile('/run/media/jarc/MESSDATEN-MK3/HiWi Cordova/animation/output/Torsion_woYawCorr');
% base_wyawcorr  = fullfile('/run/media/jarc/MESSDATEN-MK3/HiWi Cordova/animation/output/Torsion_wYawCorr');
% base_wyawcorr  = fullfile('/run/media/jarc/MESSDATEN-MK3/HiWi Cordova/animation/output/Torsion_wYawCorr_AoI_1');

base_list = {base_woyawcorr, base_wyawcorr};

blender_raw = readmatrix(fullfile('Blender_Gier', 'torsion_Gier.csv'), 'NumHeaderLines', 1);
blender_baseline = -(blender_raw(:) - 90);
blender_baseline = blender_baseline(START_FRAME:min(END_FRAME, numel(blender_baseline)));

yaw_raw = readmatrix(fullfile('Blender_Gier', 'rotor_center_z_rotation.csv'), 'NumHeaderLines', 1);
yaw_angle_data = yaw_raw(:, 2) - yaw_raw(1, 1);

fig = figure('Units', 'inches', 'Position', [1, 1, PLOT_SCALE_FACTOR * 6.4, PLOT_SCALE_FACTOR * 4.8]);
tl  = tiledlayout(fig, 3, 1, 'TileSpacing', 'compact', 'Padding', 'compact');

ax  = nexttile(tl, 1);
ax2 = nexttile(tl, 2);
ax1 = nexttile(tl, 3);

hold(ax, 'on');
hold(ax2, 'on');

c2_color = [0.1725, 0.6275, 0.1725]; % Matplotlib 'C2' green
plot(ax, blender_baseline, 'Color', c2_color, 'DisplayName', 'Blender Baseline');

for b_idx = 1:numel(base_list)
    base = base_list{b_idx};
    paths = dir(fullfile(base, 'Tor_*'));
    paths = paths([paths.isdir]);

    assert(~isempty(paths), 'No Tor_* directories found in %s', base);

    names = 0:(numel(paths) - 1);

    % ---------------------------------------------------------------------
    % blender_data = readSemicolonCSV(fullfile('sandbox', 'BLENDER Blade BLADE_A_1.csv'));
    real_angle = []; % blender_data.(" Winkel") - blender_data.(" Winkel")(1);
    % ---------------------------------------------------------------------

    diff_list = {};
    point_pair_diff_list = [];
    angles = [];
    tor_uncert_list = [];

    for i = 1:numel(paths)
        folder_i = fullfile(paths(i).folder, paths(i).name);
        file_1 = fullfile(folder_i, 'Blade_0_AOI_2_P1.csv');
        file_2 = fullfile(folder_i, 'Blade_0_AOI_2_P2.csv');

        df1 = readSemicolonCSV(file_1);
        df2 = readSemicolonCSV(file_2);

        sigma_1 = df1.('sigma [pixel]');
        sigma_2 = df2.('sigma [pixel]');
        disp(file_1);

        sigma_array_1 = [df1.('Sigma_X [mm]'), df1.('Sigma_Y [mm]'), df1.('Sigma_Z [mm]')];
        sigma_array_2 = [df2.('Sigma_X [mm]'), df2.('Sigma_Y [mm]'), df2.('Sigma_Z [mm]')];

        offset1 = [df1.('X [mm]'), df1.('Y [mm]'), df1.('Z [mm]')];
        offset2 = [df2.('X [mm]'), df2.('Y [mm]'), df2.('Z [mm]')];

        change1 = [df1.('U [mm]'), df1.('V [mm]'), df1.('W [mm]')];
        change2 = [df2.('U [mm]'), df2.('V [mm]'), df2.('W [mm]')];

        points1 = offset1 + change1;
        points2 = offset2 + change2;

        diff = points1 - points2;
        dU = diff(:, 1);

        bad_sigmas = (sigma_1 < 0) | (sigma_2 < 0);

        distance = vecnorm(diff, 2, 2);
        sigma_DeltaU = sqrt(sigma_array_1(:, 1).^2 + sigma_array_2(:, 1).^2);

        valid = (distance > 0) & (distance.^2 > dU.^2);
        sigma_distance = nan(size(distance));
        uncert_tor     = nan(size(distance));
        angle          = nan(size(distance));

        sigma_distance(valid) = (1.0 ./ distance(valid)) .* sqrt( ...
            diff(valid, 1).^2 .* (sigma_array_1(valid, 1).^2 + sigma_array_2(valid, 1).^2) + ...
            diff(valid, 2).^2 .* (sigma_array_1(valid, 2).^2 + sigma_array_2(valid, 2).^2) + ...
            diff(valid, 3).^2 .* (sigma_array_1(valid, 3).^2 + sigma_array_2(valid, 3).^2));

        uncert_tor(valid) = rad2deg( ...
            (1.0 ./ sqrt(distance(valid).^2 - dU(valid).^2)) .* sqrt( ...
                sigma_DeltaU(valid).^2 + ...
                (dU(valid) ./ distance(valid)).^2 .* sigma_distance(valid).^2));

        angle(valid) = rad2deg(asin(dU(valid) ./ distance(valid)));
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

        uncert_clean = uncert_tor;
        uncert_clean(bad_sigmas) = NaN;
        tor_uncert_list(end + 1, :) = uncert_clean.'; %#ok<AGROW>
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
    tor_uncert_mean = mean(tor_uncert_list(good_values, :), 1, 'omitnan');

    h_line = plot(ax, angle_mean);
    line_color = get(h_line, 'Color');
    plotShadedBand(ax, angle_mean - tor_uncert_mean, angle_mean + tor_uncert_mean, line_color, 0.25);

    n_compare = min(numel(angle_mean), numel(blender_baseline));
    absolute_error = angle_mean(1:n_compare) - blender_baseline(1:n_compare).';
    uncert_compare = tor_uncert_mean(1:n_compare);

    h_err = plot(ax2, absolute_error);
    err_color = get(h_err, 'Color');
    plotShadedBand(ax2, absolute_error - uncert_compare, absolute_error + uncert_compare, err_color, 0.25);
end

ylabel(ax, 'Average Torsion [°]');
xlim(ax, [START_FRAME, END_FRAME]);
legend(ax, {'Blender Baseline', 'w/o Yaw Correction', 'w/ Yaw Correction', 'w/ Yaw Correction (AoI 1)'}, ...
    'Location', 'northeast');
grid(ax, 'on');

grid(ax2, 'on');
ylabel(ax2, 'Absolute Error [°]');
xlim(ax2, [START_FRAME, END_FRAME]);

yaw_slice = yaw_angle_data(START_FRAME:min(END_FRAME, numel(yaw_angle_data)));
plot(ax1, yaw_slice);
xlabel(ax1, 'Frame No.');
ylabel(ax1, 'Yaw Angle Offset [°]');
grid(ax1, 'on');
xlim(ax1, [START_FRAME, END_FRAME]);

% Align y-labels across stacked tiles
ax.YLabel.Units  = 'normalized';
ax2.YLabel.Units = 'normalized';
ax1.YLabel.Units = 'normalized';
min_x = min([ax.YLabel.Position(1), ax2.YLabel.Position(1), ax1.YLabel.Position(1)]);
ax.YLabel.Position(1)  = min_x;
ax2.YLabel.Position(1) = min_x;
ax1.YLabel.Position(1) = min_x;

out_dir = fullfile('..', '..', 'graphics');
if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end
exportgraphics(fig, fullfile(out_dir, 'yaw_blender.pdf'), ...
    'ContentType', 'vector', ...
    'BackgroundColor', 'none');

%% Helper: shaded uncertainty band excluding legend entries
function plotShadedBand(ax, lower_bound, upper_bound, color_rgb, alpha_val)
    x = 1:numel(lower_bound);
    valid = ~isnan(lower_bound) & ~isnan(upper_bound);
    if ~any(valid)
        return;
    end
    xv = x(valid);
    lv = lower_bound(valid);
    uv = upper_bound(valid);
    patch(ax, [xv, fliplr(xv)], [lv, fliplr(uv)], color_rgb, ...
        'FaceAlpha', alpha_val, ...
        'EdgeColor', 'none', ...
        'HandleVisibility', 'off');
end

%% Helper: read ';' CSV with ',' decimals and skip row 1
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