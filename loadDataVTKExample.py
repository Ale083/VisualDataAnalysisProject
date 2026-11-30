#!/usr/bin/env python3
# -*- coding: utf-8 -*-

## Example script for the course Visual Computing held
## in 2024 at Hochschule Worms University of Applied Sciences.
## Based on the official VTK tutorials.
## Adapted and extended by Alexander Wiebel.

# noinspection PyUnresolvedReferences
import vtkmodules.vtkInteractionStyle
# noinspection PyUnresolvedReferences
import vtkmodules.vtkRenderingOpenGL2
from vtkmodules.vtkCommonColor import vtkNamedColors
from vtkmodules.vtkIOXML import vtkXMLImageDataReader
from vtkmodules.vtkImagingCore import vtkImageMapToColors

from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkDataSetMapper,
    vtkImageActor,
    vtkPolyDataMapper,
    vtkRenderWindow,
    vtkRenderWindowInteractor,
    vtkRenderer
)
from vtkmodules.vtkCommonDataModel import vtkImageData
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkCommonCore import vtkLookupTable

def get_program_parameters():
    import argparse
    description = 'Read a VTK image data file.'
    epilogue = ''''''
    parser = argparse.ArgumentParser(description=description, epilog=epilogue,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('filename', help='engine.vti')
    args = parser.parse_args()
    return args.filename


def main():
    colors = vtkNamedColors()

    file_name = get_program_parameters()

    # Read the source file.
    reader = vtkXMLImageDataReader()
    reader.SetFileName(file_name)

    volume = vtkImageData()
    reader.Update()
    volume.DeepCopy(reader.GetOutput())

    # Start by creating a grayscale lookup table.
    bw_lut = vtkLookupTable()
    bw_lut.SetTableRange(0,500)
    bw_lut.SetSaturationRange(0, 0)
    bw_lut.SetHueRange(0, 0)
    bw_lut.SetValueRange(0, 1)
    bw_lut.Build()  # effective built
    
    # Create slice through data 
    slice_colors = vtkImageMapToColors()
    slice_colors.SetInputConnection(reader.GetOutputPort())
    slice_colors.SetLookupTable(bw_lut)
    slice_colors.Update()
    slice = vtkImageActor()
    slice.GetMapper().SetInputConnection(slice_colors.GetOutputPort())
    slice.SetDisplayExtent(0, 255, 0, 255, 90, 90)
    slice.ForceOpaqueOn()

    # Create the Renderer
    renderer = vtkRenderer()
    renderer.AddActor(slice)
    renderer.ResetCamera()
    renderer.SetBackground(colors.GetColor3d('Silver'))

    # Create the RendererWindow
    renderer_window = vtkRenderWindow()
    renderer_window.AddRenderer(renderer)
    renderer_window.SetWindowName('ReadImageData')

    # Create the RendererWindowInteractor and display the vti file
    interactor = vtkRenderWindowInteractor()
    interactor.SetRenderWindow(renderer_window)
    style = vtkInteractorStyleTrackballCamera()
    interactor.SetInteractorStyle(style)
    interactor.Initialize()
    interactor.Start()


if __name__ == '__main__':
    main()
