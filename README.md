# Monte Carlo Annealing for the Reconstruction of Surfaces
### Dr. Markus Langner, University of Mississippi
_____________________________
### 1 Mathematical background
This work aims to bridge the gap from NP-SIMS to publication ready images, visualizing the yields and correlation coefficients. The algorithm treats the surface as a thermodynamic system, which undergoes annealing steps, to approach a surface that fits the experimental data. The main metric describing the success of the algorithm is the loss, E, describing the discrepancy between experimental and simulated Q values for each individual ion pair, m.

$$E = \sum_{m=1}^{M}(Q(m)_{sim} - Q(m)_{exp})^2$$

At each step, the software swaps 2 lattice sites at random, and checks if loss increases or decreases and then decides to accept or reject the swap. If two identical species are selected at random, the swap is rejected and the step is skipped. If loss decreases, the swap is immediately accepted, while an increase in loss can still lead to acceptance of the step, depending on a probability, P. P depends on the loss at the step in question and the temperature of the system at this step.

$$P = \mathrm{exp}\left(\frac{-\Delta E}{T}\right)$$

The temperature is an artificial value, mimicking the annealing and cooling of a thermodynamic system, which dictates the likelihood of accepting a bad swap. This keeps the algorithm from getting stuck in a local minimum. The temperature at a certain step, $T_k$ decreases at each step, between a given start and end temperature, $T_0$ and $T_K$, according to a cooling factor, $\alpha$.

$$T_k = T_0 \cdot \alpha ^k $$

### 2 Description of the dashboard
At the top of the dashboard, it is possible to upload a parameters file, which contains all the parameters for a simulation. 

<img width="864" height="241" alt="image" src="https://github.com/user-attachments/assets/67ce89cf-234a-4ae5-8334-8bcd207110ad" />

Below, the user can define if the output files should be in PDF or in PNG. PDF is better suited for typesetting in latex, while PNG is easier for microsoft word or microsoft powerpoint. It is also possible to choose a colormap for the generated heatmaps from a dropdown menu.

<img width="851" height="390" alt="image" src="https://github.com/user-attachments/assets/fdf98cda-0785-44e7-bd2a-34ba4fdfda6e" />

The Species manager handles all the species in the simulation. The textbox accepts markdown math notation for easier descriptions of chemical compounds. The ratio of each species describes how many lattice sites will be of this species and color. The colorpicker allows easy choice for representative colors for each species. The colors for several species can be identical, however, the name has to be unique. The background ratio can be auto-calculated so that the ratio = 1, by pressing the "Auto-Calc Background Ratio" button. The ratio of species can mathematically be larger than 1, but the auto-calc background ratio button will only work if the ratios of all remaining species is less than or equal to 1. Species in the species manager can be deleted by pressing the red X on the right side of the species. Colors can be changed after a simulation, to change colors in the surface map retroactively. However, names cannot be changed after a simulation is complete, because it interferes with the ion pairs, explained later.

<img width="847" height="846" alt="image" src="https://github.com/user-attachments/assets/c68be60e-a0dc-4d45-a99b-491c363b7d87" />

Correlation coefficients are set via the dropdown menu below the species manager. Available species are taken from the species manager, including background. Active ion pairs for correlation coefficients are depicted and can be deleted with the red X on the right.

<img width="849" height="662" alt="image" src="https://github.com/user-attachments/assets/0672fb86-8207-4aff-9278-571a7ffdad81" />

The parameter section gives access to all parameters in the simulation. 
The grid size describes one dimension of the lattice, so the total number of lattice sites will be the square of the grid size. The dot size is the surface area of one dot, as matplotlib defines it. It is automatically calculated based on the grid size, but can be changed manually id needed. The probe radius defines a neighborhood around each lattice site for the evaluation of dependent yields in lattice units. A value of 1 would sample the lattice site in question and it's immediate neighbors, while a value of 2 takes the immediate neighbors and secondary neighbors into account. The amount of steps describes the length of the Markov chain. The initial temperature and final temperature are necessary to calculate $T_0$ and $\alpha$. These values are also auto-calculated using the grid size, because larger grids lead to lower loss per step, which necessitates lower temperature to ensure an equal probability of accepting a bad swap.

<img width="854" height="893" alt="image" src="https://github.com/user-attachments/assets/f98468c8-0e17-4ab0-8645-2598057285c0" />

A simulation is then started by pressing the "Run Simulation" button.

### 3 Generated outputs

The dashboard gives statistics of the simulation as it finishes, including dependent and independent yields for ions, achieved Q values for ion pairs and an assessment of how many swaps were accepted because of lower loss, accepted because of the probability equation, rejected, or skipped.

<img width="1460" height="665" alt="image" src="https://github.com/user-attachments/assets/1f443e34-677e-42a5-8cad-f079f8341736" />

The simulated surface map is visible below the statistical output in a lower resolution, to decrease time delays. The graphical output also includes a plot for probability distribution for detections of each ion, a history graph for loss and temperature throughout the simulation, a histogram for Q values, a history of Q values throughout the simulation steps for each ion pair, and heatmaps for Q values for each ion pair using the previously defined colormap. 

At the bottom of the graphical output, the data for these graphs can be downloaded separately, or a tickbox triggers a high resolution rendering of all the graphical outputs, so that the figures can be downloaded together with the raw data as a ZIP file.
