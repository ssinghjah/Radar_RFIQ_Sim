file_path = "../out_h100/LW1_rx.sigmf-data";
waveform_path = "../scenario/waveforms/lfm_3p2MHz.sigmf-data"
sample_rate = 4e6; % 4 Mega Samples per second;
bytes_per_sample = 8; % 32 bit float per I and Q.
c = 299792458; % speed of light


% Read the radar waveform IQ
chirp_length = 40; % In samples. 10 microseconds x 4 MSps
waveform_prf = 10^4; % In Hz.
waveform_handle = fopen(waveform_path, 'rb');
waveform_data = fread(waveform_handle, Inf, 'float32');
fclose(waveform_handle);
waveform_iq = waveform_data(1:2:end) + 1j * waveform_data(2:2:end);
tx_chirp = waveform_iq(1:chirp_length);
##matched_filter = conj(flipud(tx_chirp(:)));
n  = (0:chirp_length-1).';
wr = 0.54 - 0.46*cos(2*pi*n/(chirp_length-1));
matched_filter = conj(flipud(tx_chirp(:) .* wr));              % noise_per_mf_output uses this filter, so it updates itself

% Read the file I/Q data
file_handle = fopen(file_path, 'rb');
num_samples = sample_rate*60; % hand-fill manually for now, specify duration of flight in seconds.
fast_time_block_length = 400; % Fast time consists of samples in the 100 microseconds of pulse repetition interval, (10 microseconds actual chirp)
slow_time_block_length = 128; % 128 pulses are combined together in one block

current_sample_num = fast_time_block_length*slow_time_block_length*100; %
current_block_num = 0; %

num_blocks = num_samples /(fast_time_block_length * slow_time_block_length);
fseek(file_handle, current_sample_num * bytes_per_sample, 'bof');

data = fread(file_handle, 2 * fast_time_block_length *slow_time_block_length , 'float32');
samples_flat = data(1:2:end) + 1j * data(2:2:end);
samples_matrix = reshape(samples_flat, fast_time_block_length, slow_time_block_length);
disp(size(samples_matrix));

range_profiles = zeros( fast_time_block_length + chirp_length - 1, slow_time_block_length);

for pulse_num = 1:slow_time_block_length
    rx_pulse = samples_matrix(:, pulse_num);
    range_profiles(:, pulse_num) = conv(rx_pulse, matched_filter, 'full');
end

% noise per sample
noise_per_sample = 1.380649e-23 * 290 * 10^(5/10) * sample_rate;
% noise at the matched filter output
noise_per_mf_output = noise_per_sample * sum(abs(matched_filter).^2);
% snr
snr  = abs(range_profiles).^2 / noise_per_mf_output;
% snr_dB
snr_dB = 10*log10(snr);
% peak SNR and its row

[peak_db, n] = max(snr_dB(:, 100));

num_doppler_bins = 512;

% The resulting FFT will be 439 x 512. Spacing = PRF / 512 = 19.53 Hz
p  = 0:slow_time_block_length-1;
wd = 0.5 - 0.5*cos(2*pi*p/(slow_time_block_length-1));
range_doppler = fftshift(fft(range_profiles .* wd, num_doppler_bins, 2), 2);
doppler_hz = (-num_doppler_bins/2 : num_doppler_bins/2-1) * waveform_prf / num_doppler_bins;
range_m = ((1:size(range_doppler,1)) - chirp_length) * c / (2*sample_rate);
snr_rd_dB = 10*log10(abs(range_doppler).^2 / (noise_per_mf_output * slow_time_block_length));

figure;
imagesc(range_m, doppler_hz, snr_rd_dB.'); axis xy; colorbar; caxis([0 50]);
xlim([0 1000]); ylim([-1000 1000]);
xlabel('Range (m)'); ylabel('Doppler (Hz)'); title('Range–Doppler map, dB above noise');










