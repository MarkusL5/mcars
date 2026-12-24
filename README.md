# Monte Carlo Annealing for the Reconstruction of Surfaces
### Dr. Markus Langner, University of Mississippi
_____________________________
### 0 Installation
- Download the entire content of the folder  
- Open anaconda prompt  
- Move to the folder containing MCARS  
- Create a dedicated environment: `conda create -n mcars python=3.11`  
- Start the mcars environment: `conda activate mcars`  
- Install the required software in this environment: `pip install -r requirements.txt `  
- Start MCARS: `python main.py` to automatically search for a free port  
- Or use `python main.py -- port XYZ` to use a specific port  
- Copy the localhost address to a browser

### Running without the dashboard
`mcars_cli.py` runs a simulation from the command line, using the same `mcars_parameters.json` the dashboard saves and loads (use "Download Config (.json)"). This is meant for batch runs on a server and for other programs, such as SAMPI, that hand MCARS a parameters file and collect the results.

- One run: `python mcars_cli.py run my_parameters.json --out results`
- Several files at once, one CPU core each: `python mcars_cli.py run a.json b.json c.json --out results --jobs 3`
- The same file with 8 different seeds, in parallel: `python mcars_cli.py run my_parameters.json --out results --seeds 8 --jobs 8`
- Other options: `--seed`, `--iterations`, `--plots png|pdf|none`, `--cmap`. If the file has no temperatures, they are estimated automatically as with "Auto-Detect Temperature Range".

Each run writes to its own folder (`results/<file name>` or `results/<file name>_seed<N>`): `status.json` (`running`, then `done` or `failed` with the error), `results.json` (seed, run time, target vs achieved values), the same final report, parameters, CSV data and plots as the dashboard's export, and `surface.npz` (site coordinates and species). A program that starts a run can watch `status.json` to know when it has finished.

One run is a single Markov chain and uses one CPU core, so a many-core machine helps by running many runs at once with `--jobs`.

With Docker, mount a folder and call the script instead of the dashboard:
`docker run --rm -v "$PWD:/data" ghcr.io/mikee9265/mcars_olemiss:latest python mcars_cli.py run /data/my_parameters.json --out /data/results --jobs 4`

The published image is built for both x86 and Arm64 (for example a DGX Spark).

### Job API (sending fits to a server)
The dashboard server also answers a small job API under `/api`, so another program (SAMPI, a script, or `curl`) can send a parameters file to a shared machine such as a DGX Spark on the lab's Tailscale network and collect the results. Fits queue up and run in parallel, one CPU core each.

- Submit: `curl -X POST --data-binary @my_parameters.json -H "Content-Type: application/json" "http://spark:8080/api/jobs?name=sample1"` (add `&seeds=8` for 8 runs with consecutive seeds). The reply lists the job ids.
- Status: `curl http://spark:8080/api/jobs/<id>` gives `queued`, `running`, `done` (with target vs achieved values) or `failed` (with the error).
- Results: `curl -o results.zip http://spark:8080/api/jobs/<id>/results.zip`, or one file with `/api/jobs/<id>/files/surface_map.png`.
- Overview: `/api/jobs` lists all jobs; `/api/health` shows workers and queue length.

A bad parameters file is refused at submit time with the reason. Settings, as environment variables: `MCARS_JOBS_DIR` (where results are kept; in Docker mount a volume at `/MCARS/jobs`), `MCARS_WORKERS` (fits at once, default all cores) and `MCARS_API_TOKEN` (if set, requests need the header `X-MCARS-Token`). Jobs still queued or running when the server stops are marked failed on the next start.

Example on the Spark: `docker run -d --restart unless-stopped -p 8080:8080 -v mcars_jobs:/MCARS/jobs ghcr.io/mikee9265/mcars_olemiss:latest`

### 1 Mathematical background
This work aims to bridge the gap from NP-SIMS to publication ready images, visualizing the yields and correlation coefficients. The algorithm treats the surface as a thermodynamic system, which undergoes annealing steps, to approach a surface that fits the experimental data. The main metric describing the success of the algorithm is the loss, E, describing the discrepancy between experimental and simulated Q values for each individual ion pair, m.

$$E = \sum_{m=1}^{M}(Q(m)_{sim} - Q(m)_{exp})^2$$

At each step, the software swaps 2 lattice sites at random, and checks if loss increases or decreases and then decides to accept or reject the swap. If two identical species are selected at random, the swap is rejected and the step is skipped. If loss decreases, the swap is immediately accepted, while an increase in loss can still lead to acceptance of the step, depending on a probability, P. P depends on the loss at the step in question and the temperature of the system at this step.

$$P = \mathrm{exp}\left(\frac{-\Delta E}{T}\right)$$

The temperature is an artificial value, mimicking the annealing and cooling of a thermodynamic system, which dictates the likelihood of accepting a bad swap. This keeps the algorithm from getting stuck in a local minimum. The temperature at a certain step, $T_k$ decreases at each step, between a given start and end temperature, $T_0$ and $T_K$, according to a cooling factor, $\alpha$.

$$T_k = T_0 \cdot \alpha ^k $$

### 2 Description of the dashboard
At the top of the dashboard, it is possible to upload a parameters file, which contains all the parameters for a simulation. 

<img width="795" height="318" alt="image" src="https://github.com/user-attachments/assets/bd69bf0b-2e7a-4737-923f-f5585c4da2b3" />

Below, the user can define if the output files should be in PDF or in PNG. PDF is better suited for typesetting in latex, while PNG is easier for microsoft word or microsoft powerpoint. It is also possible to choose a colormap for the generated heatmaps from a dropdown menu.

<img width="790" height="372" alt="image" src="https://github.com/user-attachments/assets/43b0d2e0-74cf-46bd-994f-580c0180a755" />

The Species manager handles all the species in the simulation. The textbox accepts markdown math notation for easier descriptions of chemical compounds. The ratio of each species describes how many lattice sites will be of this species and color. The colorpicker allows easy choice for representative colors for each species. The colors for several species can be identical, however, the name has to be unique. The background ratio can be auto-calculated so that the ratio = 1, by pressing the "Auto-Calc Background Ratio" button. The ratio of species can mathematically be larger than 1, but the auto-calc background ratio button will only work if the ratios of all remaining species is less than or equal to 1. Species in the species manager can be deleted by pressing the red X on the right side of the species. Colors can be changed after a simulation, to change colors in the surface map retroactively. However, names cannot be changed after a simulation is complete, because it interferes with the ion pairs, explained later. 

<img width="790" height="847" alt="image" src="https://github.com/user-attachments/assets/4797729b-704f-4ab1-9e2f-372feba37897" />

It is possible to input a complete probability distribution for any species in the species manager under "Target Probability Distributions". Select a species from the dropdown menu and enter up to 16 individual probabilities of detecting any number of this ion in a neighborhood. The chi-squared error for each individual probability is then added to the loss function and affects it as much as a Q value.

<img width="593" height="565" alt="image" src="https://github.com/user-attachments/assets/ab1cbf8b-35bf-4e14-9242-8df5ea11dfa3" />


Correlation coefficients are set via the dropdown menu below the species manager. Available species are taken from the species manager, including background. Active ion pairs for correlation coefficients are depicted and can be deleted with the red X on the right. It is now possible to set a Q value for a specific number of detected B, by enabling advanced Q tracking. The number, N, of detected B (the ion in the right dropdown menu) is then set together with the Q value. The + sign adds this to the list of advanced Q values. As soon as all Q values for all N is set, the "Add Pair" button adds all of those to the active Q values list.

<img width="789" height="924" alt="image" src="https://github.com/user-attachments/assets/bdcf506a-b189-4e29-8a27-0a0a9671392a" />

The parameter section gives access to all parameters in the simulation. 
The grid size describes one dimension of the lattice, so the total number of lattice sites will be the square of the grid size. The grid size must be an even number, because the hexagonal lattice only wraps around correctly at the edges with an even number of rows. The dot size is the surface area of one dot, as matplotlib defines it. It is automatically calculated based on the grid size, but can be changed manually id needed. The probe radius defines a neighborhood around each lattice site for the evaluation of dependent yields in lattice units. A value of 1 would sample the lattice site in question and it's immediate neighbors, while a value of 2 takes the immediate neighbors and secondary neighbors into account. The random seed makes a run reproducible: leave it blank to draw a new seed for every run, or enter the seed listed in a previous run's report (and its exported parameters file) to reproduce that run exactly. The amount of steps describes the length of the Markov chain. The initial temperature and final temperature are necessary to calculate $T_0$ and $\alpha$. These values are also auto-calculated using the grid size, because larger grids lead to lower loss per step, which necessitates lower temperature to ensure an equal probability of accepting a bad swap.

<img width="780" height="928" alt="image" src="https://github.com/user-attachments/assets/5dc2a8ac-9a29-4bce-95a2-2813b32a72c3" />

A simulation is then started by pressing the "Run Simulation" button.

### 3 Generated outputs

The dashboard gives statistics of the simulation as it finishes, including dependent and independent yields for ions, achieved Q values for ion pairs and an assessment of how many swaps were accepted because of lower loss, accepted because of the probability equation, rejected, or skipped.

<img width="1630" height="1102" alt="image" src="https://github.com/user-attachments/assets/d477199e-7b66-4a72-a0e8-f9522afbaabe" />

The simulated surface map is visible below the statistical output in a lower resolution, to decrease time delays. The graphical output also includes a plot for probability distribution for detections of each ion, a history graph for loss and temperature throughout the simulation, a history of Q values throughout the simulation steps for each ion pair, and heatmaps for Q values for each ion pair using the previously defined colormap. The probability distribution for Q values is interactive and by clicking on a specific ion pair, that data will be plotted in the graph. This improves visibility in this graph.

At the bottom of the graphical output, the data for these graphs can be downloaded separately, or a tickbox triggers a high resolution rendering of all the graphical outputs, so that the figures can be downloaded together with the raw data as a ZIP file.
