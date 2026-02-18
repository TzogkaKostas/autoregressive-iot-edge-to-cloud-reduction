1. .txt for every variable. 
    timestamp and its value.
    summary at start of the file. mean, variance, min, max etc
2.  graph for each variable.
    mean, variance (separate graph), raw value
3. adf and kpss test.
   1. analysis table
4. refactor
    data_analysis dir
        visualization
        stationary_check
    input_data
5. run_algorithm fix error and run a final run to check results.
6. test per python AR library

   


1. completed a first draft of the full simulation
2. comment on results with k=10, p=5, d=0.1: 
    divergence fails almost everytime. prediction are not good.
    few flushes to the cloud, because buffer is stays always small, smaller than p
    ARI close to 0. is evaluation process correct?
3. mention data analys work
    plots per variable with rolling mean/variance. cloud as well
    statistics per variable, rolling variance, mean, diff, residuals etc
    stationary test with ADF and KPSS
4. river: supports online training/prediction but you have to keep one moderl per variable. no support for vectors.
5. var, varmax, darts don't support online or vector training



1. when divergence fails, we have an epoch end -> model must be reset.






-------------------------------------------------------------------------------


######################################################
1. πιο συχνη επικοινωνια. ειχα σκοπο να τελειωσω σε αυτο το εξαμηνο.
# 2. we would like the back-end processing to ensue to implement change detection algorithms like CUSUM
3. explain simualtion. mention that we use MultiOutputRegressor of an online base regressor (partial_fit)
4. bad prediction of Projections
5. stationary ?
6. stationarization techniques -> only last 2 points
7. is evaluation correct?


TODO:
1. use only stationary
2. fill the whole buffer before checking divergence
3. find complexity of SGDREGRESSOR.
4. mine: maybe implement myself SGD
######################################################




######################################################
1. Το πρώτο που ήθελα να ξεκαθαρίσουμε είναι τα σημεία που τρέχουν όλοι
αυτοί οι αλγόριθμοι/μηχανισμοί. Έστω ότι έχουμε το σύστημα:
        Cloud/backend <- [data] <- Edge server <- [data] <- IoT device.
Η αρχική μου κατανόηση από το paper σας ήταν ότι ο αλγόριθμος R τρέχει
στον edge server και ο στόχος του είναι να κάνει κάποιου είδους
compression στα δεδομένα και να στέλνει μόνο ένα μέρος τους στο
cloud/backend. Ο τρόπος που το κάνει είναι μέσω του εντοπισμού διαφόρας
(όπως έχουμε περιγράψει και οι δυο μας στα προήγουμενα μας email) μεταξύ
stream και buffer που είναι μεγαλύτερη ενός συγκεκριμένου ορίου.
Ενώ οι αλγόριθμοι CUSUM και MAR θα τρέχουν στο cloud/backend καθώς εκεί
υπάρχει μεγαλύτερο computational power και μνήμη καθώς και μεγαλύτερο
ιστορικό δεδομένων από πολλά ίσως IoT devices, το οποίο επιτρέπει το
τρέξιμο πιο περίπλοκων αλγορίθμων όπως ο SGD. Ο στόχος των αλγορίθμων
CUSUM και MAR είναι ο εντοπισμός κάποιου anomaly στα δεδομένα.
Έχω καταλάβει, σωστά;

όλοι αυτοί οι αλγόριθμοι επειδή διαπιστώνουν την ομοιότητα ή διαφορά
μεταξύ των ροών τρέχουν στο σημείο που υπάρχει και ο buffer. αν τους
έτρεχες "πιο μέσα" στο cloud θα έπρεπε να μεταφέρεις εκεί δεδομένα που
αναιρεί τη λογική του σχήματος. το πλεονέκτημά τους (μαζί με το SGD) είναι
ότι είναι online/iterative δηλαδή μία νέα μέτρηση (vector, scalar) δεν
απαιτεί όλα τα προηγούμενα για να πάρει απόφαση αλλά ένα μικρό subset ή
κάποιες παραμέτρους (βλέπε CUSUM).

Είπατε ότι:
> αν τους έτρεχες "πιο μέσα" στο cloud θα έπρεπε να μεταφέρεις εκεί
δεδομένα που αναιρεί τη λογική του σχήματος
Κι εγώ αυτό σκέφτηκα αρχίκα αλλά στο paper αναφέρεται:
'Another objective that we may pursue in the design of the update signal
mechanism is to discover changes in the input stream (original feed) ...'
'... we would like the _back-end_ processing to ensue to implement change
detection algorithms like CUSUM'
Από αυτό συμπέρανα ότι ο μηχανισμός θα τρέχει στο back-end και ξεκίνησα να
πρόβληματίζομαι για τον λόγο που θα έτρεχε εκει πέρα.
#####################################################


######################################################
Μετα απο μια αναλυση των δεδομενων βλεπω οτι τα περισσοτερα variables δεν
ειναι stationary. Αυτο δεν επηρεαζει παρα πολυ το auto regression,
δυσκολευοντας το να κανει καλα predictions?

προφανώς το non-stationarity έρχεται σε πλήρη αντίθεση με το full sample
training requirement που αναφέρεις εξαρχής.
######################################################


######################################################
δεν νομίζω ότι το input μπορεί
να περάσει από stationarization (είναι και η φύση του δείγματος -
λειτουργία/context πλοίου που πυροδοτεί το non-stationarity)

diff only needs the last 2 data points
######################################################

######################################################
is evaluation correct?
######################################################


######################################################
> 2. Είπατε ‘για να διατηρήσουμε μία χρονική συνέπεια … ενδεχομένως να
> προκαλέσει κάποια ένταση προωθήσεων του buffer’. Γιατί η χρονική συνέπεια
> θα προκαλέσει ένταση προωθήσεων;

χρονική συνέπεια σημαίνει ότι τα δεδομένα εφόσον τυχαία επιλεγούν προς
είσοδο στο buffer Θα μπουν στο tail του (ουρά). έτσι μπορούμε να φτιάξουμε
τα MAR Projections. αυτό μπορεί να δώσει ευκολότερα αποκλίσεις μεταξύ των
δύο Projections με αποτέλεσμα συντομότερα να ζητάει ο αλγόριθμος τον
τερματισμό εποχής και την προώθηση δεδομένων. πάλι αυτό είναι μία εκτίμησή
μου - it remains to be verified μέσα από τις προσομοιώσεις.
######################################################


######################################################
- skip-n
######################################################









######################################################
- we can't fit using p vectors and predict using the whole buffer

- later try different model hyperparams
- maybe RobustScaler
- maybe stationarization?

- maybe some wrappers in simulation for loop
- refactor start + i in flush_buffer_to_cloud
- read paper to find evaluation
- pylinting
- check if linewidths is really needed
- docker, venv etc
- readme

# - update notebook to show that less features are used
# - experiments with different used columns
# - store results in google colab for stathes? create a reporting tool.
# - paramter for scaling or not in simulation
# - use non-capilizated words in config.json
# add n_stream and n_cloud in plots
# - parallel jobs in hydra
# - refactor run_dir date. date/hour/ like hydra
# - create run_experiments.sh file.
# - store results in git-lfs?
# - do some data analysis in order to find range of StandardScaler
# - review contents of metrics.json, config.json etc 
# - how does scaling work? where does it scale the data?
# - rename t to time
# - rename d, p, k?
# - review model.py
# - remove if selected_k <= 1: from save_results
# - split summary logs 3 parts. first must be 'simulation ended'
# - be able to use only some columns
# - what is NMI?
######################################################
