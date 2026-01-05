function progetto()
% =========================================================================
% Progetto: Spherical Separation con Gaussian Kernel
% File: progetto_sferico.m
% =========================================================================

    % 1. Caricamento e Preparazione Dati
    if exist('dataset63.mat', 'file')
        load('dataset63.mat');
        disp('File dataset63.mat caricato.');
    else
        error('File dataset63.mat non trovato.');
    end

    % Normalizzo i dati affinché abbiano media 0 e deviazione standard 1.
    % Questo rende il parametro sigma=5 significativo.
    % I dati sugli assi variano da 0 a 100. Il kernel gaussiano usa la formula
    % e^((-||x-y||^2)/(2sigma^2)). Con sigma=5, il denominatore è 2*5^2 = 50.
    % Se due punti distano anche solo 20 unità (che nel grafico è poco), la distanza al quadrato è 400.
    % Il kernel diventa e^{-400/50} circa 0.0003. Con questi dati "grandi" e un
    % sigma "piccolo", l'algoritmo vede tutti i punti come infinitamente distanti tra loro.
    % Non riuscirebbe a trovare una soluzione sensata e collassa su z=0.
    X = zscore(X);

    % Parametri fissati
    SIGMA = 5;
    K_FOLD_OUTER = 10; % Per la valutazione dell'errore
    K_FOLD_INNER = 5;  % Per la Model Selection

    % Separazione dei set A (Positivi +1) e B (Negativi -1)
    % Indici per A e B
    idx_A = find(y == 1); #vettore che contiene tutti gli indici dei punti positivi
    idx_B = find(y == -1);

    % Divido il dataset originale in due matrici separate, una contenente tutti i punti positivi (A)
    % l'altra contenente tutti i punti negativi.
    A_full = X(idx_A, :);
    B_full = X(idx_B, :);
    fprintf('Numero campioni Set A (+1): %d\n', length(idx_A));
    fprintf('Numero campioni Set B (-1): %d\n', length(idx_B));

    % Creo una struttura dati nuova per gestire gli indici nella Cross Validation
    % Contiene all'inizio tutti i punti di A, poi tutti i punti di B. Esempio:
    % (Valore)    (Indice riga)
    %  [  +1  ]        1
    %  [  +1  ]        2
    %  [  +1  ]        3
    %  [  -1  ]        4
    %  [  -1  ]        5
    % Ora ho una corrispondenza perfetta basata sull'indice di riga. Dato un numero casuale 4:
    % Vado alla riga 4 di DataAll e trovo il punto [10, 11, 12].
    % Vado alla riga 4 di LabelsAll e trova l'etichetta -1.
    DataAll = [A_full; B_full];
    % ones(length(idx_A), 1): creo un vettore colonna lungo quanto A pieno di valori 1,
    LabelsAll = [ones(length(idx_A), 1); -ones(length(idx_B), 1)];
    N_samples = size(DataAll, 1);  %conto quante righe totali ho nel dataset completo

    % =========================================================================
    % 3. Esecuzione Bilevel Cross Validation (Funzione esterna)
    % =========================================================================
    % =========================================================================
    % 3. Esecuzione Bilevel Cross Validation (Funzione esterna)
    % =========================================================================
    [cv_results, best_C_last] = run_bilevel_cv(DataAll, LabelsAll, N_samples, K_FOLD_OUTER, K_FOLD_INNER, SIGMA);

    % Risultato finale
    fprintf('\n============================================\n');
    fprintf('PERFORMANCE INDEXES (Average over %d folds)\n', K_FOLD_OUTER);
    fprintf('============================================\n\n');
    
    fprintf('--- Training Set Metrics ---\n');
    fprintf('Average Training Correctness: %.2f%%\n', mean(cv_results.train_acc) * 100);
    fprintf('Average Training Sensitivity: %.2f%%\n', mean(cv_results.train_sens) * 100);
    fprintf('Average Training Specificity: %.2f%%\n', mean(cv_results.train_spec) * 100);
    fprintf('Average Training F-score:     %.4f\n',   mean(cv_results.train_fscore));
    
    fprintf('\n--- Testing Set Metrics ---\n');
    fprintf('Average Testing Correctness:  %.2f%%\n', mean(cv_results.test_acc) * 100);
    fprintf('Average Testing Sensitivity:  %.2f%%\n', mean(cv_results.test_sens) * 100);
    fprintf('Average Testing Specificity:  %.2f%%\n', mean(cv_results.test_spec) * 100);
    fprintf('Average Testing F-score:      %.4f\n',   mean(cv_results.test_fscore));
    
    fprintf('============================================\n');

    % =========================================================================
    % 4. Visualizzazione 3D Finale (Funzione esterna)
    % =========================================================================
    % Passiamo l'ultimo best_C trovato dalla CV come nel codice originale
    plot_sphere_3d(A_full, B_full, best_C_last, SIGMA);

end
