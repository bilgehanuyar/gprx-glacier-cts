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
for s in 1 2; do python -c "MODE='xfreq';SEED=$s;exec(open('/content/gprx/cnn5.py').read())" > p5_xfreq_s$s.log 2>&1; done
python -c "MODE='lgo';SEED=1;exec(open('/content/gprx/cnn5.py').read())" > p5_lgo_s1.log 2>&1
wait $BP
python -c "MODE='e2e';SEED=1;exec(open('/content/gprx/cnn5.py').read())" > p5_e2e_s1.log 2>&1
echo ALLDONE
