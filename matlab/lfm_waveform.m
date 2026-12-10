%% LFM radar waveform transmitted by LW1 (echo_twin): 3.2 MHz up-chirp, 10 us pulse, 100 us PRI, 4 MS/s.
% Reads the actual transmitted SigMF recording if present (cf32_le), otherwise synthesises it.
% Creates lfm_waveform.fig.
fs = 4e6; B = 3.2e6; T = 10e-6; PRI = 100e-6; Pt = 4;   % sample rate, sweep, pulse width, PRI, power [W]
c = 299792458;
N = round(T*fs); Npri = round(PRI*fs);
t = (0:N-1).'/fs;
s = exp(1j*2*pi*(0.5*(B/T)*t.^2 - 0.5*B*t));            % analytic chirp, -B/2 -> +B/2, |s| = 1
f = fullfile('..', 'scenario', 'waveforms', 'lfm_3p2MHz.sigmf-data');
if exist(f, 'file')
    fid = fopen(f, 'r'); raw = fread(fid, [2, 3*Npri], 'float32'); fclose(fid);
    x = complex(raw(1, :), raw(2, :)).';                 % first 3 PRIs of the recording
    src = 'from lfm\_3p2MHz.sigmf-data';
else
    x = repmat([s; zeros(Npri - N, 1)], 3, 1);
    src = 'synthesised';
end
x = sqrt(Pt) * x;                                         % sqrt(W): unit magnitude = 4 W
p = x(1:N);                                               % first pulse
tt = (0:numel(x)-1).'/fs;

fig = figure('Name', 'LFM waveform', 'Position', [80 80 1200 820]);
subplot(2, 2, 1); hold on; grid on;
plot(t*1e6, real(p), '.-'); plot(t*1e6, imag(p), '.-');
xlabel('time [\mus]'); ylabel('amplitude [sqrt(W)]'); legend('I', 'Q'); title(['One pulse (', src, ')']);
subplot(2, 2, 2); hold on; grid on;
fi = diff(unwrap(angle(p)))/(2*pi)*fs;                   % measured instantaneous frequency
plot(t(1:end-1)*1e6 + 0.5/fs*1e6, fi/1e6, 'o'); plot(t*1e6, ((B/T)*t - B/2)/1e6, '-');
xlabel('time [\mus]'); ylabel('frequency [MHz]'); legend('from samples', 'B/T \cdot t - B/2', 'Location', 'northwest');
title(sprintf('Instantaneous frequency: %.1f MHz sweep in %.0f \\mus', B/1e6, T*1e6));
subplot(2, 2, 3); hold on; grid on;
plot(tt*1e6, real(x)); plot(tt*1e6, abs(x), 'k', 'LineWidth', 1.2);
xlabel('time [\mus]'); ylabel('amplitude [sqrt(W)]'); legend('I', '|x|');
title(sprintf('Pulse train: PRI %.0f \\mus, duty %.0f %%', PRI*1e6, 100*T/PRI));
subplot(2, 2, 4); hold on; grid on;
up = 8; M = 2^nextpow2(2*N)*up;                            % matched filter (autocorrelation), interpolated
Pf = fft(s, M/up); Pf = Pf .* conj(Pf);
Pz = [Pf(1:end/2); zeros(M - numel(Pf), 1); Pf(end/2+1:end)];
r = fftshift(ifft(Pz)) * up;
lag = ((0:M-1).' - M/2)/(fs*up);
plot(lag*c/2, 20*log10(abs(r)/max(abs(r))));
xlim([-300 300]); ylim([-50 3]); xlabel('range offset [m]'); ylabel('dB');
title(sprintf('Matched-filter output: resolution c/2B = %.1f m', c/(2*B)));
if exist('OCTAVE_VERSION', 'builtin'), print(fig, 'lfm_waveform.png', '-dpng', '-r110');
else, savefig(fig, 'lfm_waveform.fig'); end
