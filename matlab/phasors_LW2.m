%% I/Q phasors at LW2, t = 27.3 s (echo_twin, Pt = 4 W, RCS 0.073 m^2, Yagi antennas: boresights facing
% each other, tilted up 65 deg). Values from the engine logs (path_loss.csv / phase_doppler.csv). Creates phasors_LW2.fig.
Pt_dBm = 36.0206;                     % transmit power [dBm] (4 W)
PL_direct = 96.5935;   ph_direct = -28.7715;     % LW1 -> LW2 free-space loss [dB], phase change [deg]
PL_hop1   = 90.6482;   ph_hop1   = -155.1137;    % LW1 -> UAV
PL_hop2   = 90.6442;   ph_hop2   = -74.0467;     % UAV -> LW2
G_direct  = -21.4093 + -21.4145;                 % LW1 gain toward LW2 + LW2 gain toward LW1 (elevation nulls) [dBi]
Gt_hop1   = -4.8693;                             % LW1 gain toward the UAV [dBi]
Gr_hop2   = -4.8565;                             % LW2 gain toward the UAV [dBi]
G_sigma   = 20.9702;                             % reflection gain 10log10(4*pi*sigma/lambda^2), sigma = 0.073 m^2

amp  = @(dBm) sqrt(10.^((dBm - 30)/10));                    % dBm -> sqrt(W)
gain = @(L, ph) 10.^(-L/20) .* exp(1j*deg2rad(ph));          % link phasor (amplitude ratio, phase change)
tx = amp(Pt_dBm);                                             % transmitted sample (I = 1, Q = 0) in sqrt(W)
hd = gain(PL_direct, ph_direct); h1 = gain(PL_hop1, ph_hop1); h2 = gain(PL_hop2, ph_hop2);
direct = tx * 10^(G_direct/20) * hd;                         % antenna gains are real (no phase)
echo   = tx * 10^(Gt_hop1/20) * h1 * 10^(G_sigma/20) * h2 * 10^(Gr_hop2/20);   % reflection: real gain, no phase
net    = direct + echo;
dbm = @(z) 10*log10(abs(z).^2) + 30;
pd  = @(z) mod(rad2deg(angle(z)), 360);
lab = @(name, z, unit) sprintf('%s: %.3e %s, %.2f deg', name, abs(z), unit, pd(z));
arrow = @(z, s, c, w) quiver(0, 0, real(z)*s, imag(z)*s, 0, 'Color', c, 'LineWidth', w, 'MaxHeadSize', 0.4);

fig = figure('Name', 'Phasors at LW2', 'Position', [80 80 1500 520]);
% 1) transmitted at LW1
subplot(1, 3, 1); hold on; grid on; axis equal;
arrow(tx, 1, 'k', 2); xlim([-2.5 2.5]); ylim([-2.5 2.5]);
xlabel('I [sqrt(W)]'); ylabel('Q [sqrt(W)]'); title('Transmitted at LW1');
legend(sprintf('%.2f sqrt(W), 0 deg (%.2f dBm)', abs(tx), Pt_dBm), 'Location', 'southwest');
% 2) link gains
subplot(1, 3, 2); hold on; grid on; axis equal; k = 1e5;
arrow(hd, k, [0 0.45 0.74], 2); arrow(h1, k, [0.47 0.67 0.19], 2); arrow(h2, k, [0.85 0.33 0.1], 2);
xlim([-4 4]); ylim([-4 4]); xlabel('I [x10^-5]'); ylabel('Q [x10^-5]'); title('Free-space links');
legend(lab('LW1-LW2', hd, ''), lab('LW1-UAV', h1, ''), lab('UAV-LW2', h2, ''), 'Location', 'southwest');
% 3) received at LW2
ax3 = subplot(1, 3, 3); hold on; grid on; axis equal; k = 1e7;
arrow(direct, k, [0 0.45 0.74], 3); arrow(echo, k, [0.85 0.33 0.1], 2); arrow(net, k, 'k', 1.2);
xlim([-3 3]); ylim([-3 3]); xlabel('I [x10^-7 sqrt(W)]'); ylabel('Q [x10^-7 sqrt(W)]');
title('Received at LW2');
legend(lab('direct', direct, 'sqrt(W)'), lab('echo', echo, 'sqrt(W)'), lab('net', net, 'sqrt(W)'), 'Location', 'southwest');
% inset: echo added at the tip of the direct phasor (x1e-8)
p = get(ax3, 'Position');
axes('Position', [p(1) + 0.03, p(2) + p(4)*0.58, p(3)*0.36, p(4)*0.36]); hold on; grid on; axis equal;
quiver(0, 0, real(echo)*1e8, imag(echo)*1e8, 0, 'Color', [0.85 0.33 0.1], 'LineWidth', 1.5, 'MaxHeadSize', 0.5);
plot(0, 0, 's', 'Color', [0 0.45 0.74]); plot(real(echo)*1e8, imag(echo)*1e8, 'kx', 'LineWidth', 1.5);
r = abs(echo)*1e8*1.5; xlim([-r r]); ylim([-r r]); title('echo at direct tip (x10^-8)', 'FontSize', 8);
fprintf('direct %.4f dBm %.2f deg | echo %.4f dBm %.2f deg | net %.4f dBm %.2f deg\n', ...
        dbm(direct), pd(direct), dbm(echo), pd(echo), dbm(net), pd(net));
if exist('OCTAVE_VERSION', 'builtin'), print(fig, 'phasors_LW2.png', '-dpng', '-r110');
else, savefig(fig, 'phasors_LW2.fig'); end
