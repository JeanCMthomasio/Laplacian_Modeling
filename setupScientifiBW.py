import matplotlib as mpl
from pathlib import Path

# Get matplotlib's style directory
stylelib_path = Path(mpl.get_configdir()) / "stylelib"
stylelib_path.mkdir(parents=True, exist_ok=True)

# Save the style file
style_file = stylelib_path / "scientific_bw.mplstyle"

style_content = """
# Scientific Black-on-White Style
figure.facecolor: white
figure.edgecolor: white

axes.facecolor: white
axes.edgecolor: black
axes.linewidth: 1.0
axes.grid: False
axes.titlesize: 11
axes.labelsize: 10
axes.labelcolor: black
axes.axisbelow: True
axes.prop_cycle: cycler('color', ['black', 'black', 'black', 'black']) + cycler('linestyle', ['-', '--', ':', '-.'])

grid.color: black
grid.linestyle: :
grid.linewidth: 0.5
grid.alpha: 0.3

lines.linewidth: 1.75
lines.color: black
lines.markersize: 6

patch.edgecolor: black
patch.facecolor: white
patch.linewidth: 1.0

font.family: serif
font.size: 10
text.color: black

legend.frameon: True
legend.framealpha: 1.0
legend.facecolor: white
legend.edgecolor: black
legend.fontsize: 9

xtick.color: black
xtick.labelsize: 9
xtick.direction: in
ytick.color: black
ytick.labelsize: 9
ytick.direction: in

savefig.facecolor: white
savefig.edgecolor: white
savefig.dpi: 500
savefig.bbox: tight
savefig.pad_inches: 0.1
"""

with open(style_file, 'w') as f:
    f.write(style_content)

print(f"Style installed to: {style_file}")
print("\nNow you can use it in any script with:")
print("plt.style.use('scientific_bw')")
from matplotlib import pyplot as plt
plt.style.use('scientific_bw')