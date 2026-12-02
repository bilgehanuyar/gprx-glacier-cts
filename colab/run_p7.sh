set -x
cd /content/gprx
pip install -q remotezip netCDF4 h5netcdf
python -c "import urllib.request; urllib.request.urlretrieve('https://zenodo.org/records/23101577/files/thickness_cts_points.arrow?download=1','/content/gprx/thickness_cts_points.arrow')"
python convert.py amenfonna bergmesterbreen elfenbeinbreen fimbulisen kroppbreen ragna_mariebreen slakbreen von_postbreen > conv0.out 2>&1 &
python convert.py antoniabreen dronbreen etonbreen finsterwalderbreen lofthusbreen rugaasfonna svellnosbreen winsnesbreen > conv1.out 2>&1 &
python convert.py austfonna edvardbreen filantropbreen jinnbreen moysalbreen scott_turnerbreen vallakrabreen > conv2.out 2>&1 &
wait
ls compact/*.npz | wc -l
python bedx.py > bedx.log 2>&1 &
BP=$!
run() { python -c "MODE='$1';NORM='$2';K=$3;SEED=$4;exec(open('/content/gprx/cnn6.py').read())" > r6_$1_$2_$3_$4.log 2>&1; }
run lgo I 8 0
run lgo I 8 1
run lgo I 8 2
run xfreq I 8 0
run xfreq T 8 0
run lgo T 8 0
run lgo I 0 0
wait $BP
run e2e I 8 0
echo ALLDONE
