# PyInstaller build: pyinstaller packaging/stonemaker.spec
# Makes a folder with StoneMaker (the app) and stonemaker-cli (the command line), sharing one copy of the libraries.
import sys
from PyInstaller.utils.hooks import collect_data_files, collect_submodules


root = SPECPATH + "/.."
import glob
import os

datas = [(p, "stonemaker/presets/" + os.path.basename(os.path.dirname(p)))
         for p in glob.glob(root + "/stonemaker/presets/*/*.json") + glob.glob(root + "/stonemaker/presets/*/*.jpg")]
datas += [(p, "stonemaker/data") for p in glob.glob(root + "/stonemaker/data/*.json")]   # filament library snapshot
datas += [(p, "stonemaker/data") for p in glob.glob(root + "/stonemaker/data/*.npz")]    # calibration coupon shapes
datas += [(p, "stonemaker/data") for p in glob.glob(root + "/stonemaker/data/*.cl")]     # the renderer
datas += [(root + "/stonemaker/gui/icon.png", "stonemaker/gui"), (root + "/stonemaker/gui/icon.ico", "stonemaker/gui")]
datas += collect_data_files("trimesh") + collect_data_files("pyvista")
hidden = ["stonemaker.engines.jade", "stonemaker.engines.marble", "stonemaker.engines.granite", "stonemaker.engines.weathered", "stonemaker.preview",
          "stonemaker.pipeline", "stonemaker.coupon", "stonemaker.gui.calibrate", "stonemaker.gui.renderwindow", "stonemaker.render", "pyopencl", "vtkmodules.util.numpy_support"] + collect_submodules("pyvistaqt")
# optional extras that trimesh, pyvista or scikit-image try to import but StoneMaker never needs
excludes = ["tkinter", "IPython", "jupyter", "notebook", "pytest", "sklearn", "pandas",
            "imageio_ffmpeg", "cryptography", "torch", "shapely", "rtree", "pyglet", "sympy",
            "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtQuick", "PySide6.QtQml",
            "PySide6.Qt3DCore", "PySide6.QtMultimedia", "PySide6.QtCharts", "PySide6.QtDataVisualization"]
# VTK modules pyvista can load but StoneMaker's 3D view never uses (keeps the download hundreds of MB smaller)
VTK_UNUSED = [
    "vtkAcceleratorsVTKmCore",
    "vtkAcceleratorsVTKmDataModel",
    "vtkAcceleratorsVTKmFilters",
    "vtkCommonCache",
    "vtkDomainsChemistry",
    "vtkDomainsChemistryOpenGL2",
    "vtkFiltersAMR",
    "vtkFiltersCellGrid",
    "vtkFiltersFlowPaths",
    "vtkFiltersGeneric",
    "vtkFiltersGeometryPreview",
    "vtkFiltersHyperTree",
    "vtkFiltersImaging",
    "vtkFiltersMeshing",
    "vtkFiltersParallel",
    "vtkFiltersParallelDIY2",
    "vtkFiltersParallelImaging",
    "vtkFiltersParallelStatistics",
    "vtkFiltersPoints",
    "vtkFiltersProgrammable",
    "vtkFiltersReduction",
    "vtkFiltersSMP",
    "vtkFiltersSelection",
    "vtkFiltersTemporal",
    "vtkFiltersTensor",
    "vtkFiltersTopology",
    "vtkGeovisCore",
    "vtkIOAMR",
    "vtkIOAsynchronous",
    "vtkIOAvmesh",
    "vtkIOCGNSReader",
    "vtkIOCONVERGECFD",
    "vtkIOCellGrid",
    "vtkIOCesium3DTiles",
    "vtkIOChemistry",
    "vtkIOCityGML",
    "vtkIOERF",
    "vtkIOEnSight",
    "vtkIOEngys",
    "vtkIOExodus",
    "vtkIOExport",
    "vtkIOExportGL2PS",
    "vtkIOExportPDF",
    "vtkIOFDS",
    "vtkIOFLUENTCFF",
    "vtkIOGeoJSON",
    "vtkIOH5Rage",
    "vtkIOH5part",
    "vtkIOHDF",
    "vtkIOIOSS",
    "vtkIOImport",
    "vtkIOInfovis",
    "vtkIOLANLX3D",
    "vtkIOLSDyna",
    "vtkIOMINC",
    "vtkIOMotionFX",
    "vtkIOMovie",
    "vtkIONetCDF",
    "vtkIOOMF",
    "vtkIOOggTheora",
    "vtkIOPIO",
    "vtkIOParallel",
    "vtkIOParallelExodus",
    "vtkIOParallelLSDyna",
    "vtkIOParallelXML",
    "vtkIOSQL",
    "vtkIOSegY",
    "vtkIOTRUCHAS",
    "vtkIOTecplotTable",
    "vtkIOVPIC",
    "vtkIOVeraOut",
    "vtkIOVideo",
    "vtkIOXdmf2",
    "vtkImagingFourier",
    "vtkImagingMorphological",
    "vtkImagingOpenGL2",
    "vtkImagingStatistics",
    "vtkImagingStencil",
    "vtkInfovisCore",
    "vtkInfovisLayout",
    "vtkRenderingCellGrid",
    "vtkRenderingExternal",
    "vtkRenderingGL2PSOpenGL2",
    "vtkRenderingGridAxes",
    "vtkRenderingLICOpenGL2",
    "vtkRenderingParallel",
    "vtkRenderingSceneGraph",
    "vtkRenderingVR",
    "vtkRenderingVRModels",
    "vtkRenderingVolumeAMR",
    "vtkRenderingVtkJS",
    "vtkRenderingWebXR",
    "vtkSerializationManager",
    "vtkTestingRendering",
    "vtkTestingSerialization",
    "vtkViewsInfovis",
    "vtkWebCore",
    "vtkWebGLExporter",
]
excludes += ["vtkmodules." + m for m in VTK_UNUSED]
icon = root + "/stonemaker/gui/icon.ico"

a = Analysis([root + "/packaging/launch_gui.py", root + "/packaging/launch_cli.py"], pathex=[root],
             datas=datas, hiddenimports=hidden, excludes=excludes, noarchive=False)
pyz = PYZ(a.pure)
gui = EXE(pyz, [s for s in a.scripts if "launch_cli" not in s[0]], exclude_binaries=True, name="StoneMaker",
          console=False, icon=icon)
cli = EXE(pyz, [s for s in a.scripts if "launch_gui" not in s[0]], exclude_binaries=True, name="stonemaker-cli",
          console=True, icon=icon)
coll = COLLECT(gui, cli, a.binaries, a.datas, name="StoneMaker")
