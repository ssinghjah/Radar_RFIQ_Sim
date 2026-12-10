%% Scenario: LW1, LW2 and the UAV trajectory (echo_twin, UAV at 10 m/s). Creates scenario.fig.
LW1 = [35.727484, -78.695912]; LW2 = [35.728211, -78.700923];       % lat, lon [deg]
HOME = [35.727490, -78.696133];                                      % take-off / landing point = origin
t_mark = 27.3;                                                       % midway instant [s]
if exist('readmatrix', 'file'), M = readmatrix('uav_trajectory.csv');   % columns: time, lat, lon, alt_msl,
else, M = dlmread('uav_trajectory.csv', ',', 1, 0); end                  % east, north, up, speed
T = struct('time_s', M(:, 1), 'lat_deg', M(:, 2), 'lon_deg', M(:, 3), 'up_m', M(:, 7), 'speed_mps', M(:, 8));
lat0 = HOME(1); lon0 = HOME(2); R = 6371000;                         % local east/north about the take-off point
en = @(lat, lon) [deg2rad(lon - lon0)*R*cosd(lat0), deg2rad(lat - lat0)*R];
p1 = en(LW1(1), LW1(2)); p2 = en(LW2(1), LW2(2)); pu = en(T.lat_deg, T.lon_deg);
[~, i] = min(abs(T.time_s - t_mark));
fig = figure('Name', 'Scenario', 'Position', [80 80 1300 560]);
subplot(1, 2, 1); hold on; grid on; axis equal;
scatter(pu(:, 1), pu(:, 2), 6, T.time_s, 'filled'); cb = colorbar; ylabel(cb, 'time [s]');
plot(p1(1), p1(2), '^', 'MarkerSize', 12, 'MarkerFaceColor', [0 0.45 0.74], 'MarkerEdgeColor', 'k');
plot(p2(1), p2(2), 's', 'MarkerSize', 12, 'MarkerFaceColor', [0.93 0.69 0.13], 'MarkerEdgeColor', 'k');
plot(pu(i, 1), pu(i, 2), 'o', 'MarkerSize', 16, 'LineWidth', 2, 'MarkerEdgeColor', 'r');   % instant of interest
plot([p1(1) pu(i, 1) p2(1)], [p1(2) pu(i, 2) p2(2)], 'k--'); plot([p1(1) p2(1)], [p1(2) p2(2)], ':', 'Color', [0.5 0.5 0.5]);
text(p1(1) + 8, p1(2) - 12, 'LW1 (Tx + Rx)'); text(p2(1) + 8, p2(2) - 12, 'LW2 (Rx)');
plot(0, 0, 'ko', 'MarkerSize', 7); text(0, -16, 'take-off / landing (origin)', 'HorizontalAlignment', 'center');
text(pu(i, 1), pu(i, 2) + 14, sprintf('t = %.3f s', T.time_s(i)), 'HorizontalAlignment', 'center', 'Color', 'r');
xlabel('East of take-off point [m]'); ylabel('North of take-off point [m]'); ylim([-140 220]);
subplot(1, 2, 2); hold on; grid on;
[ax, h1, h2] = plotyy(T.time_s, T.up_m, T.time_s, T.speed_mps);
set([h1 h2], 'LineWidth', 1.5); ylabel(ax(1), 'altitude above ground [m]'); ylabel(ax(2), 'ground speed [m/s]');
set(ax(2), 'YLim', [0 12]); hold(ax(1), 'on'); hold(ax(2), 'on');
plot(ax(1), T.time_s(i), T.up_m(i), 'o', 'MarkerSize', 11, 'LineWidth', 2, 'MarkerEdgeColor', 'r');
plot(ax(2), T.time_s(i), T.speed_mps(i), 'o', 'MarkerSize', 11, 'LineWidth', 2, 'MarkerEdgeColor', 'r');
xlabel('time [s]');
if exist('OCTAVE_VERSION', 'builtin'), print(fig, 'scenario.png', '-dpng', '-r110');
else, savefig(fig, 'scenario.fig'); end
