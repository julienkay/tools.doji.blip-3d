# Editor window

**Window > AI > BLIP-3D** makes textured objects from a prompt or from pictures, and saves each one as a GLB asset in your project.

![The BLIP-3D window with a finished object](../images/window.png)

## Make an object

1. Describe the object under **Text**, or add one to four views of the same object under **Pictures**. You can drop pictures anywhere on the window, from the Project window or from a file browser. A picture with a transparent background works best.
2. Choose **Generate**.

The first time, AI Model Hub asks to download the models. The view shows the coarse form first, then the shape, then the textured object. You can keep working in the Editor, and close the window, while the object is made. Scripts don't recompile until it is done. Entering Play mode stops the generation, after a question. The Editor can pause for a few seconds at a time, for example while a model loads.

| Option | Effect |
| --- | --- |
| Detail | **High** doubles the resolution of the shape. It takes many times longer and needs a GPU with 8 GB or more. |
| Speed | **Fast** takes 12 steps in each flow instead of 24. The object takes about half the time, with less detail. |
| Seed | The same input and seed give the same object. While the dice is on, each object gets a new seed. |
| Advanced > Max triangles | The largest number of triangles of the mesh, from 1,000 to 300,000. Fewer triangles make a lighter asset with less detail. |
| Advanced > Texture size | The side of each texture in pixels. Twice the size takes four times the memory. |

## Use the result

Drag in the view to turn the object, scroll to zoom, and double-click to reset the view. **Add to Scene** places the object at the center of the Scene view.

The strip below the view keeps your earlier objects. Drag one into a scene or onto a field. Its context menu also has **Use Its Input**, which brings back the prompt or pictures with the same options, and **Delete**.

## Folders

The window's ⋮ menu has two settings:

- **Output Folder**: where new objects go. The default is `Assets/BLIP-3D`.
- **Model Folder**: a folder with GGUF files you already have. Files that are not there come from AI Model Hub.
