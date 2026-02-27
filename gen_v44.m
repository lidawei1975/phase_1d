



[d1,Params,d2]=readpipe_1D("../../ft1/"+fname+".ft1");

peaks =load("peaks3_"+fname+".txt");

% inconsistency for black only
if max(peaks(:,1)) > length(d1)
    peaks(:,1)=peaks(:,1)/2;
end

nsize=length(d1);

down=1;
while nsize>nsize_target
    nsize=nsize/2;
    down=down*2;
end

up=1;
while nsize<nsize_target
    nsize=nsize*2;
    up=up*2;
end

ntrain_size = nsize;
peaks(:,1)=peaks(:,1)/down*up;

npeak=size(peaks,1);


phase_step=(phase_end-phase_start)/ntrain;
t=0:ntrain-1;
phases=t.*phase_step+phase_start;

ppm_rescale = nsize_target/131072;

peak_movements=(200*ppm_rescale)+3800*ppm_rescale*rand(ntrain,1);


load r2_fwhh_zf2.mat
fwhhs_2 = fwhhs*ppm_rescale;
load r2_fwhh_zf4.mat
fwhhs_4 = fwhhs*ppm_rescale;
load r2_fwhh_zf8.mat
fwhhs_8 = fwhhs*ppm_rescale;
load r2_fwhh_zf16.mat
fwhhs_16 = fwhhs*ppm_rescale;
load r2_fwhh_zf32.mat
fwhhs_32 = fwhhs*ppm_rescale;
load r2_fwhh_zf64.mat
fwhhs_64 = fwhhs*ppm_rescale;
load r2_fwhh_zf128.mat
fwhhs_128 = fwhhs*ppm_rescale;
r2s_table = r2s;

% Lipid peak r2 and zf combinations to simulate a very wide peak
lipid_r2s=[0.0005,0.001,0.002,0.004];
lipid_zfs=[16,32,64,128];
[lipid_r2s, lipid_zfs] = ndgrid(lipid_r2s, lipid_zfs);
lipid_r2s=reshape(lipid_r2s,16,1);
lipid_zfs=reshape(lipid_zfs,16,1);

bg_r2s=[0.01 0.02 0.05];
bg_zfs=[8,16,32,64];
[bg_r2s, bg_zfs] = ndgrid(bg_r2s, bg_zfs);
bg_r2s=reshape(bg_r2s,12,1);
bg_zfs=reshape(bg_zfs,12,1);


clear coor;
clear label;
coor=zeros(ntrain*3,ntrain_size);
% coor2=zeros(ntrain,ntrain_size);

tic;
for n=1:ntrain

    zf=zfs(n);

    phase=phases(n);
    
    npeak=size(peaks,1);
    peaks0=peaks;

    peaks0(:,1)=randomBlockShift(peaks0(:,1),8192*ppm_rescale);

    flag_rand=rand(1,1);
    to_remove=[];
    % 15% chance to remove all peaks from 0 to 32768
    if flag_rand<0.10
        to_remove=find(peaks0(:,1)<nsize/4);
    % 15% chance to remove all peaks  from 0 to 65536
    elseif flag_rand<0.20
        to_remove=find(peaks0(:,1)<nsize/2);
    % 15% chance to remove all peaks from 65536 to 131072
    elseif flag_rand<0.30
        to_remove=find(peaks0(:,1)>nsize/2);
    % 15% chance to remove all peaks from 98304 to 131072
    elseif flag_rand<0.40
        to_remove=find(peaks0(:,1)>nsize*3/4);
    % 15% change to only keep peaks in the range [32768, 65536]
    elseif flag_rand<0.50
        to_remove=find(peaks0(:,1)<nsize/2 | peaks0(:,1)>nsize*3/4);
    % 15% chance to only keep peaks in the range [32768, 65536]
    elseif flag_rand<0.60
        to_remove=find(peaks0(:,1)<nsize/4 | peaks0(:,1)>nsize/2);
    elseif flag_rand<0.65
        % 5% chance to remove random 80% peaks
        rp=rand(size(peaks0,1),1);
        to_remove=find(rp<0.6);
    elseif flag_rand<0.70
        % 5% chance to remove random 60% peaks
        rp=rand(size(peaks0,1),1);
        to_remove=find(rp<0.6);
    end
    % note. Remaining 30% chance to keep all peaks
    peaks0(to_remove,:)=[];

    if size(peaks0,1)<=10
        peaks0=peaks;
    end

    npeak=size(peaks0,1);

    % random move peaks and random change heights
    pm=peak_movements(n);
    peaks0(:,1)=peaks0(:,1) + rand(npeak,1)*pm*2-pm;
    peaks0(:,2)=peaks0(:,2).* (rand(npeak,1)*4.8+0.2);
    
    
    positions=peaks0(:,1)-nsize/2;
    positions=positions + rand(size(positions))*0.5-1;
    heights=peaks0(:,2);


    r2=0.00005+0.00025*rand(1,1);
    r2s=r2*(rand(size(positions))/5+0.9);


    if zf == 2
        fwhhs = interp1(r2s_table, fwhhs_2, r2s, 'spline', 'extrap');
    elseif zf == 4
        fwhhs = interp1(r2s_table, fwhhs_4, r2s, 'spline', 'extrap');
    elseif zf == 8
        fwhhs = interp1(r2s_table, fwhhs_8, r2s, 'spline', 'extrap');
    elseif zf == 16
        fwhhs = interp1(r2s_table, fwhhs_16, r2s, 'spline', 'extrap');
    end

    % [y01,y02]=exact_fit_v3(r2s,positions,heights,nsize,nsize/zf);

    npeak=length(positions);
    random_flag2=rand(1,1);

    % case 1, add one random shadow peak 
    if random_flag2 < 0.3
        g1_shadow_pos = positions + (rand(1,1)-0.5) .* 2.0 .* fwhhs;
        g1_shadow_a1 = heights .* (0.01+0.09*rand(1,1));
        positions=[positions;g1_shadow_pos];
        heights=[heights;g1_shadow_a1];
        r2s=[r2s;r2s/3];

    % for group2, add two random shaow peak, one in left and one in right
    elseif random_flag2 < 0.6
        g21_shadow_pos = positions + rand(1,1) .* 1.0 .* fwhhs;
        g21_shadow_a1 = heights .* (0.01+0.09*rand(1,1));
        g22_shadow_pos = positions - rand(1,1) .* 1.0 .* fwhhs;
        g22_shadow_a1 = heights .* (0.01+0.09*rand(1,1));
        positions=[positions;g21_shadow_pos;g22_shadow_pos];
        heights=[heights;g21_shadow_a1;g22_shadow_a1];
        r2s=[r2s;r2s/3;r2s/3];

    % Do nothing for group 3. 
    end
    
    % get simulated frq spectrum
    [y1,y2]=exact_fit_v3(r2s,positions,heights,nsize,nsize/zf);


    % LIPID code
    % code to insert very wide lipid peaks
    if rand(1,1)>0.6

        n_16=mod(n,16);
        if n_16 == 0
            n_16 = 16;
        end
    
        phase=phases(n);
        lipid_zf=lipid_zfs(n_16);
        lipid_r2=lipid_r2s(n_16);
    
        if lipid_zf == 16
            fwhh = interp1(r2s_table, fwhhs_16, lipid_r2, 'spline', 'extrap');
        elseif lipid_zf == 32
            fwhh = interp1(r2s_table, fwhhs_32, lipid_r2, 'spline', 'extrap');
        elseif lipid_zf == 64
            fwhh = interp1(r2s_table, fwhhs_64, lipid_r2, 'spline', 'extrap');
        elseif lipid_zf == 128
            fwhh = interp1(r2s_table, fwhhs_128, lipid_r2, 'spline', 'extrap');
        end
        
        k = randi([3, 6]);
        pos1 = rand(k,1)*60000*ppm_rescale+40000*ppm_rescale;
        a1 = (rand(k,1)*0.45+0.05);
    
        
    
        for m=1:randi([1, 2])
            k=randi([8, 16]);
            p_start = 40000*ppm_rescale+rand(1,1)*60000*ppm_rescale;
            nums = generate_n_numbers(k,p_start,fwhh); % 16 numbers starts from p_start, with neighboring distance from 1 to 2.0 of fwhh
            if ~isreal(nums)
                disp('error');
            end
            pos1 = [pos1; nums];
            a1 = [a1; rand(k,1)*0.45+0.05];
        end
    
        for m=1:randi([1, 3])
            p_start = 40000*ppm_rescale+rand(1,1)*60000*ppm_rescale;
            nums = generate_3_numbers(p_start,fwhh); % 4 numbers starts from p_start, with neighboring distance from 1 to 2.0 of fwhh
            if ~isreal(nums)
                disp('error');
            end
            pos1 = [pos1; nums];
            a_random=rand(1,1);
            a1 = [a1; a_random*0.5;a_random;a_random*0.5];
        end
        
        
        lipid_positions=pos1-nsize/2;
        lipid_positions=lipid_positions + rand(size(lipid_positions))*0.5-1;
        lipid_heights=a1;
    
        lipid_npeak = length(lipid_positions);
    
        r2_lipid_peak = lipid_r2 * (rand(lipid_npeak,1)*0.6+0.7);
    
    
    
        if lipid_zf == 16
            fwhhs = interp1(r2s_table, fwhhs_16, r2_lipid_peak, 'spline', 'extrap');
        elseif lipid_zf == 32
            fwhhs = interp1(r2s_table, fwhhs_32, r2_lipid_peak, 'spline', 'extrap');
        elseif lipid_zf == 64
            fwhhs = interp1(r2s_table, fwhhs_64, r2_lipid_peak, 'spline', 'extrap');
        elseif lipid_zf == 128
            fwhhs = interp1(r2s_table, fwhhs_128, r2_lipid_peak, 'spline', 'extrap');
        end
    
    
        lipid_npeak=length(lipid_positions);
        random_flag2=rand(1,1);
    
        % case 1, add one random shadow peak 
        if random_flag2 < 0.3
            g1_shadow_pos = lipid_positions + (rand(1,1)-0.5) .* 2.0 .* fwhhs;
            g1_shadow_a1 = lipid_heights .* (0.01+0.09*rand(1,1));
            lipid_positions=[lipid_positions;g1_shadow_pos];
            lipid_heights=[lipid_heights;g1_shadow_a1];
            r2_lipid_peak=[r2_lipid_peak;r2_lipid_peak/3];
    
        % for group2, add two random shaow peak, one in left and one in right
        elseif random_flag2 < 0.6
            g21_shadow_pos = lipid_positions + rand(1,1) .* 1.0 .* fwhhs;
            g21_shadow_a1 = lipid_heights .* (0.01+0.09*rand(1,1));
            g22_shadow_pos = lipid_positions - rand(1,1) .* 1.0 .* fwhhs;
            g22_shadow_a1 = lipid_heights .* (0.01+0.09*rand(1,1));
            lipid_positions=[lipid_positions;g21_shadow_pos;g22_shadow_pos];
            lipid_heights=[lipid_heights;g21_shadow_a1;g22_shadow_a1];
            r2_lipid_peak=[r2_lipid_peak;r2_lipid_peak/3;r2_lipid_peak/3];
    
        % Do nothing for group 3. 
        end
        
        % get simulated frq spectrum
        [lipid_y1,lipid_y2]=exact_fit_v3(r2_lipid_peak,lipid_positions,lipid_heights,nsize,nsize/lipid_zf);
    
    
        lipid_scale = max(lipid_y1(:))/max(y1(:))*(1+rand(1,1));
        lipid_y1 = lipid_y1/lipid_scale;
        lipid_y2 = lipid_y2/lipid_scale;

        % Combine them
        y1=y1+lipid_y1;
        y2=y2+lipid_y2;
        max_lipid_pos=max(lipid_positions);
        min_lipid_pos=min(lipid_positions);
    else
        % fill empty arraies to make below code valid
        lipid_npeak = 0;
        max_lipid_pos =0;
        min_lipid_pos = ntrain_size;
    end

    % Backgroud code
    if rand(1,1)>0.7
        n_12=mod(n,12);
        if n_12 == 0
            n_12 = 12;
        end
    
        bg_zf=bg_zfs(n_12);
        bg_r2=bg_r2s(n_12);
    
        if bg_zf == 16
            fwhh = interp1(r2s_table, fwhhs_16, bg_r2, 'spline', 'extrap');
        elseif bg_zf == 32
            fwhh = interp1(r2s_table, fwhhs_32, bg_r2, 'spline', 'extrap');
        elseif bg_zf == 64
            fwhh = interp1(r2s_table, fwhhs_64, bg_r2, 'spline', 'extrap');
        elseif bg_zf == 8
            fwhh = interp1(r2s_table, fwhhs_8, bg_r2, 'spline', 'extrap');
        end
        
        bg_pos1 = rand(1,1)*60000*ppm_rescale+40000*ppm_rescale;
        bg_a1 = (rand(1,1)*0.25+0.25);
    
        
        for m=1:1
            p_start = 40000*ppm_rescale+rand(1,1)*60000*ppm_rescale;
            nums = generate_2_numbers(p_start,fwhh/2); % 4 numbers starts from p_start, with neighboring distance from 1 to 2.0 of fwhh
            if ~isreal(nums)
                disp('error');
            end
            bg_pos1 = [bg_pos1; nums];
            a_random=rand(1,1);
            bg_a1 = [bg_a1; a_random*0.5;a_random];
        end
    
        bg_positions=bg_pos1-nsize/2;
        bg_positions=bg_positions + rand(size(bg_positions))*0.5-1;
        bg_heights=bg_a1;
    
        bg_npeak = length(bg_positions);
    
        r2_bg_peak = bg_r2 * (rand(bg_npeak,1)*0.6+0.7);
    
    
    
        if bg_zf == 16
            fwhhs = interp1(r2s_table, fwhhs_16, r2_bg_peak, 'spline', 'extrap');
        elseif bg_zf == 32
            fwhhs = interp1(r2s_table, fwhhs_32, r2_bg_peak, 'spline', 'extrap');
        elseif bg_zf == 64
            fwhhs = interp1(r2s_table, fwhhs_64, r2_bg_peak, 'spline', 'extrap');
        elseif bg_zf == 8
            fwhhs = interp1(r2s_table, fwhhs_8, r2_bg_peak, 'spline', 'extrap');
        end
    
    
        bg_npeak=length(bg_positions);
        random_flag2=rand(1,1);
    
        % case 1, add one random shadow peak 
        if random_flag2 < 0.3
            g1_shadow_pos = bg_positions + (rand(1,1)-0.5) .* 2.0 .* fwhhs;
            g1_shadow_bg_a1 = bg_heights .* (0.01+0.09*rand(1,1));
            bg_positions=[bg_positions;g1_shadow_pos];
            bg_heights=[bg_heights;g1_shadow_bg_a1];
            r2_bg_peak=[r2_bg_peak;r2_bg_peak/3];
    
        % for group2, add two random shaow peak, one in left and one in right
        elseif random_flag2 < 0.6
            g21_shadow_pos = bg_positions + rand(1,1) .* 1.0 .* fwhhs;
            g21_shadow_bg_a1 = bg_heights .* (0.01+0.09*rand(1,1));
            g22_shadow_pos = bg_positions - rand(1,1) .* 1.0 .* fwhhs;
            g22_shadow_bg_a1 = bg_heights .* (0.01+0.09*rand(1,1));
            bg_positions=[bg_positions;g21_shadow_pos;g22_shadow_pos];
            bg_heights=[bg_heights;g21_shadow_bg_a1;g22_shadow_bg_a1];
            r2_bg_peak=[r2_bg_peak;r2_bg_peak/3;r2_bg_peak/3];
    
        % Do nothing for group 3. 
        end
        
        % get simulated frq spectrum
        [bg_y1,bg_y2]=exact_fit_v3(r2_bg_peak,bg_positions,bg_heights,nsize,nsize/bg_zf);

        bg_scale = max(bg_y1(:))/max(y1(:))/(0.05+rand(1,1)*0.1);
        bg_y1 = bg_y1/bg_scale;
        bg_y2 = bg_y2/bg_scale;

        % Combine them
        y1=y1+bg_y1;
        y2=y2+bg_y2;
        max_bg_pos=max(bg_positions);
        min_bg_pos=min(bg_positions);

    else
        bg_npeak = 0;
        max_bg_pos = 0;
        min_bg_pos = ntrain_size;
    end


    center_of_peaks = 0.0;
    total_mass = 0.0;
    for m=1:npeak
        center_of_peaks = center_of_peaks + positions(m)*heights(m);
        total_mass = total_mass + heights(m);
    end
    for m=1:lipid_npeak
        center_of_peaks = center_of_peaks + lipid_positions(m)*lipid_heights(m)/lipid_scale;
        total_mass = total_mass + lipid_heights(m)/lipid_scale;
    end
    for m=1:bg_npeak
        center_of_peaks = center_of_peaks + bg_positions(m)*bg_heights(m)/bg_scale;
        total_mass = total_mass + bg_heights(m)/bg_scale;
    end
    
    center_of_peaks = center_of_peaks/total_mass;
    extension = ( max([max(positions),max_lipid_pos,max_bg_pos]) - min([min(positions),min_lipid_pos,min_bg_pos]) )/2.0;
 
    phase_step = 2.0*phase/extension;
    x=0:nsize-1;
    x=x';
    phase_left1 = -(center_of_peaks + nsize/2)*phase_step;
    phase_array1 = x*phase_step+phase_left1;
    phase_left2 = (center_of_peaks + nsize/2)*phase_step;
    phase_array2 = -x*phase_step+phase_left2;

    if rand(1,1)>0.5
        phase_array=phase_array1;
    else
        phase_array=phase_array2;
    end

    rnumber=rand(1,1);

    if(rnumber>1.5)
        % y1 is the spectrum without phase error
        % generate spectrum with phase error of -phase and phase
        yn=y1.*cos(phase_array+phase) + y2.*sin(phase_array+phase);
        yp=y1.*cos(phase_array+phase) + y2.*sin(phase_array-phase);
        yy=y1.*cos(phase_array) + y2.*sin(phase_array);

    elseif(rnumber>1.1)
        yn=y1.*cos(phase_array+phase) + y2.*sin(phase_array+phase);
        yp=y1.*cos(phase_array+phase) + y2.*sin(phase_array-phase);
        yy=y1;
    else
        yn=y1.*cos(phase) + y2.*sin(phase);
        yp=y1.*cos(phase) + y2.*sin(-phase);
        yy=y1;
    end

    % coor2(n,:)=y01/max(y01(:));

    coor(ntrain+1-n,:)=yn/max(yn(:));
    coor(ntrain+n,:)=yy/max(yy(:));
    coor(ntrain*2+n,:)=yp/max(yp(:));
    
    toc;
    fprintf('%d out of %d, fname is %s\n',n,ntrain,fname);
end


toc;


label=[zeros(ntrain,1);ones(ntrain,1);2*ones(ntrain,1)];

coor=single(coor);
label=single(label);
eval(strcat("save ",fname2,".mat coor label zfs"));



% Get real and imag part of (perfectly phased) spectral with both real and
% iamge data
% Following 3 parameters should have the same size.
% r2: r2 relaxization constant
% pos: peak pos: from -nx2/2 to nx2/2
% inten: peak height
function [y1,y2]=exact_fit_v3(r2,pos,inten,nx2,nx)

    
    x=0:nx-1;
    
    sp = power(sin(pi * 0.5 + pi * 0.448 / nx * x), 3.684); 
    sp(1)=0.5;
    sp(nx+1:nx2)=0;
    x=0:nx2-1;
    
    yr = zeros(size(x));
    yi = zeros(size(x));

    for m=1:length(pos)
    
        yr = yr + inten(m) * cos((0.5 - pos(m) / nx2) * 2 * pi .* x) .* exp(-r2(m) * x) ;
        yi = yi - inten(m) * sin((0.5 - pos(m) / nx2) * 2 * pi .* x) .* exp(-r2(m) * x);

    end
    
    
    z=fft(yr.* sp+1i*yi.* sp);
    
    y1=real(z);
    y2=imag(z);
    
    
    y1=y1';
    y2=y2'; 

end

function finalArray = randomBlockShift(inputArray,partitionSize)
   
    partitionedArray = ceil(inputArray / partitionSize);
    permutationMap = randperm(16)';
    partitionedArrayPertubated = permutationMap(partitionedArray);
    
    % 3. Calculate the final array by applying the shift
    % The formula calculates the difference in partitions, scales it by the
    % partition size, and adds this shift to the original values.
    finalArray = inputArray + (partitionedArrayPertubated - partitionedArray) * partitionSize;
end
    
    
function nums = generate_n_numbers(n,x,fwhh)
    nums = zeros(n,1);
    nums(1) = x;
    for i = 2:n
        step = (rand(1,1)*1.5+0.5)*fwhh;
        nums(i) = nums(i-1) + step;
    end
end

    
function nums = generate_3_numbers(x,fwhh)
    nums = zeros(3,1);
    nums(1) = x;
    step = (rand(1,1)+1)*fwhh;
    nums(2) = nums(1)+step;
    nums(3) = nums(2)+step;
end

    
function nums = generate_2_numbers(x,fwhh)
    nums = zeros(2,1);
    nums(1) = x;
    step = (rand(1,1)+1)*fwhh;
    nums(2) = nums(1)+step;
end