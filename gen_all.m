 
for nsize_target= [32768, 65536, 131072]

    if nsize_target == 32768
        name_ext = "_32k";
    elseif nsize_target == 65536
        name_ext = "_64k";
    else
        name_ext = "_128k";
    end

    ntrain = 1000;
    fname = "urine";
    fname2= "data5/coor15" + name_ext + "_urine";
    phase_start=0.010;
    phase_end=0.30;
    choices = [2, 4, 8];
    randomIndex = randi(3,ntrain,1);
    zfs = choices(randomIndex);
    gen_v44;

    ntrain = 1000;
    fname = "serum";
    fname2= "data5/coor15" + name_ext + "_serum";
    phase_start=0.010;
    phase_end=0.30;
    choices = [2, 4, 8];
    randomIndex = randi(3,ntrain,1);
    zfs = choices(randomIndex);
    gen_v44;

    ntrain = 1000;
    fname = "black";
    fname2= "data5/coor15" + name_ext + "_black";
    phase_start=0.010;
    phase_end=0.30;
    choices = [2, 4, 8];
    randomIndex = randi(3,ntrain,1);
    zfs = choices(randomIndex);
    gen_v44;






    ntrain = 1000;
    fname = "serum";
    fname2= "data5/cooro" + name_ext + "_serum";
    phase_start=0.01;
    phase_end=0.60;
    choices = [2,4,8];
    randomIndex = randi(3,ntrain,1);
    zfs = choices(randomIndex);
    gen_v45;

    ntrain = 1000;
    fname = "urine";
    fname2= "data5/cooro" + name_ext + "_urine";
    phase_start=0.01;
    phase_end=0.60;
    choices = [2,4,8];
    randomIndex = randi(3,ntrain,1);
    zfs = choices(randomIndex);
    gen_v45;

    ntrain = 1000;
    fname = "black";
    fname2= "data5/cooro" + name_ext + "_black";
    phase_start=0.010;
    phase_end=0.30;
    choices = [2, 4, 8];
    randomIndex = randi(3,ntrain,1);
    zfs = choices(randomIndex);
    gen_v45;

end


