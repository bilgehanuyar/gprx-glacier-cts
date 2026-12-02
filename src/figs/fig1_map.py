"""Fig 1: study area. Per-glacier frequency category from compact npz antenna strings (NOT arrow mode).
Only the 23 glaciers with converted radar profiles (evaluation set). Coastline: Natural Earth 10m land (public domain), local copy."""
import glob, sys, numpy as np, pandas as pd, pyarrow.feather as pf, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, cartopy.crs as ccrs, cartopy.io.shapereader as shp
from shapely.geometry import box
OUT = sys.argv[1]
L = pf.read_table('/home/claude/data/svalgpr/dl/thickness_cts_points.arrow', columns=['glacier','easting','northing','temperate_frac']).to_pandas()
fr = {}
for f in glob.glob('/home/claude/data/svalgpr/compact/*.npz'):
    g = f.split('/')[-1].split('-')[0]; fr.setdefault(g, set()).add(float(str(np.load(f)['antenna']).split(' ')[0]))
cat = {g: ('25 MHz only' if s == {25.0} else '100 MHz only' if s == {100.0} else 'mixed (25/50/100 MHz)') for g, s in fr.items()}
G = L[L.glacier.isin(fr)].groupby('glacier').agg(e=('easting','median'), n=('northing','median'), tf=('temperate_frac','mean'), N=('easting','size')).reset_index()
G['cat'] = G.glacier.map(cat); G = G.sort_values('n', ascending=False).reset_index(drop=True); G['id'] = np.arange(1, len(G) + 1)
G.to_csv(OUT + '/fig1_glaciers.csv', index=False); assert len(G) == 23
col = {'25 MHz only': '#1b6ca8', '100 MHz only': '#d1495b', 'mixed (25/50/100 MHz)': '#edae49'}
land = [g.intersection(box(5, 74, 35, 82)) for g in shp.Reader('/home/claude/data/ne/ne_10m_land.shp').geometries() if g.intersects(box(5, 74, 35, 82))]
utm = ccrs.UTM(33); pc = ccrs.PlateCarree()
from pyproj import Transformer
T = Transformer.from_crs(4326, 32633, always_xy=True)
def inside(ext, e, n):
    xs, ys = T.transform([ext[0], ext[1], ext[0], ext[1]], [ext[2], ext[2], ext[3], ext[3]]); return min(xs) < e < max(xs) and min(ys) < n < max(ys)
OFF = {'dronbreen': (9000, 6000), 'moysalbreen': (-14000, 9000), 'lofthusbreen': (-2000, 13000), 'rugaasfonna': (6000, -9000),
       'bergmesterbreen': (14000, 2000), 'svellnosbreen': (-14000, -9000), 'scott_turnerbreen': (-6000, 7000),
       'edvardbreen': (5000, 4000), 'vallakrabreen': (-15000, -5000), 'ragna_mariebreen': (4000, -4500)}
OFFA = {'austfonna': (15000, 12000), 'amenfonna': (-75000, 15000), 'winsnesbreen': (20000, 0), 'etonbreen': (15000, -22000),
        'antoniabreen': (-60000, -25000), 'finsterwalderbreen': (12000, -22000)}
fig = plt.figure(figsize=(7.4, 4.6))
EB = [15.3, 18.6, 77.55, 78.45]
def panel(pos, ext, zoom, title):
    ax = fig.add_axes(pos, projection=utm); ax.set_extent(ext, pc); ax.set_facecolor('#dbe9f4')
    ax.add_geometries(land, pc, facecolor='#f2f2f2', edgecolor='#666666', lw=0.4)
    for c, d in G.groupby('cat'):
        ax.scatter(d.e, d.n, s=8 + 0.35 * np.sqrt(d.N), c=col[c], edgecolor='k', lw=0.5, transform=utm, zorder=3)
    for _, r in G.iterrows():
        if zoom != inside(EB, r.e, r.n) or not inside(ext, r.e, r.n): continue
        O = OFF if zoom else OFFA; dx, dy = O.get(r.glacier, (2500, 1500) if zoom else (5000, 2500))
        ax.annotate(r.glacier.replace('_', ' '), (r.e, r.n), (r.e + dx, r.n + dy), xycoords=utm._as_mpl_transform(ax), textcoords=utm._as_mpl_transform(ax),
                    fontsize=5.3, zorder=4, arrowprops=dict(arrowstyle='-', lw=0.3, color='#444') if r.glacier in O else None)
    gl = ax.gridlines(draw_labels=True, lw=0.3, color='grey', x_inline=False, y_inline=False); gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {'size': 6}; ax.set_title(title, fontsize=8, loc='left'); return ax
a = panel([0.02, 0.05, 0.46, 0.88], [10.5, 28, 76.4, 80.6], False, '(a) Svalbard')
xs, ys = T.transform([EB[0], EB[1], EB[1], EB[0], EB[0]], [EB[2], EB[2], EB[3], EB[3], EB[2]]); a.plot(xs, ys, transform=utm, color='k', lw=0.6, zorder=5)
b = panel([0.52, 0.05, 0.46, 0.88], EB, True, '(b) central Spitsbergen (box in a)')
for c in col: a.scatter([], [], s=30, c=col[c], edgecolor='k', lw=0.5, label=f'{c} (n={(G.cat == c).sum()})')
a.legend(loc='lower left', fontsize=6, title='Antenna frequency (marker area ~ sqrt(traces))', title_fontsize=5.5, framealpha=0.95)
fig.savefig(OUT + '/Fig1_study_area_v2.png', dpi=300, bbox_inches='tight'); fig.savefig(OUT + '/Fig1_study_area_v2.pdf', bbox_inches='tight')
