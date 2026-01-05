function [results, best_C_last] = run_bilevel_cv(DataAll, LabelsAll, N_samples, K_FOLD_OUTER, K_FOLD_INNER, SIGMA)
    % =========================================================================
    % 3. Bilevel Cross Validation
    % =========================================================================

    % Generazione partizioni per Outer CV (10-fold)
    %Se non mescolo gli indici e provassi a fare una CV prendendo il 10% dei dati come Test Set, potrei prendere solo punti in A
    rand_indices = randperm(N_samples); % mescolo gli indici dei campioni in modo casuale
    fold_size = floor(N_samples / K_FOLD_OUTER); %floor: arrotondo per difetto

    % Inizializzazione vettori per le metriche
    results = struct();
    results.train_acc = zeros(K_FOLD_OUTER, 1);
    results.train_sens = zeros(K_FOLD_OUTER, 1);
    results.train_spec = zeros(K_FOLD_OUTER, 1);
    results.train_fscore = zeros(K_FOLD_OUTER, 1);
    
    results.test_acc = zeros(K_FOLD_OUTER, 1);
    results.test_sens = zeros(K_FOLD_OUTER, 1);
    results.test_spec = zeros(K_FOLD_OUTER, 1);
    results.test_fscore = zeros(K_FOLD_OUTER, 1);

    disp('Inizio Bilevel Cross-Validation...');

    best_C_last = 0; % Variabile per salvare l'ultimo C (serve per il plot)

    for i = 1:K_FOLD_OUTER
        fprintf('\n--- Outer Fold %d/%d ---\n', i, K_FOLD_OUTER);

        % Definizione indici Test e Train per questo fold
        idx_start = (i-1)*fold_size + 1; %inizio fold corrente
        idx_end = i*fold_size;  %fine fold corrente
        if i == K_FOLD_OUTER
            idx_end = N_samples; % Prendi i rimanenti nell'ultimo fold
        end

        test_indices = rand_indices(idx_start:idx_end); % Indici dei campioni di test per questo fold
        train_indices = setdiff(rand_indices, test_indices);

        % Suddivisione dati in training e test per questo fold
        X_train = DataAll(train_indices, :);
        y_train = LabelsAll(train_indices);
        X_test  = DataAll(test_indices, :);
        y_test  = LabelsAll(test_indices);

        % Suddivisione del training set in A (positivi) e B (negativi) locali
        % cosi posso trovare x0 come il baricentro del set A, ma in questo caso devo prendere solo A_loc
        A_loc = X_train(y_train == 1, :);  % Campioni positivi nel training set
        B_loc = X_train(y_train == -1, :);
        m_loc = size(A_loc, 1);  % Numero di campioni positivi
        k_loc = size(B_loc, 1);   % Numero di campioni negativi
        r_loc = min(m_loc, k_loc);  % Dimensione del set più piccolo

        % Da traccia: C >= 1 / (2r)
        C_min = 1 / (2 * r_loc);

        % Griglia geometrica per C
        C_grid = C_min * [1, 10, 50, 100, 500, 1000];

        % --- Inner Cross Validation (Model Selection) ---
        best_acc_inner = -1; % Inizializzo la migliore accuracy interna
        best_C = C_grid(1);  % Inizializzo il migliore C con il primo valore della griglia

        % Indici per Inner CV (5-fold) su X_train
        N_train = size(X_train, 1);
        inner_rand_idx = randperm(N_train);
        inner_fold_size = floor(N_train / K_FOLD_INNER);

        for c_val = C_grid  % Ciclo su tutti i valori di C da testare
            acc_accum = 0;

            for j = 1:K_FOLD_INNER
                % Split Inner: suddivisione in validation e training per il fold interno
                idx_in_start = (j-1)*inner_fold_size + 1;
                idx_in_end = j*inner_fold_size;
                if j == K_FOLD_INNER, idx_in_end = N_train; end % Prendi tutti i rimanenti nell'ultimo fold
                val_idx_rel = inner_rand_idx(idx_in_start:idx_in_end); % Indici di validation
                tr_idx_rel  = setdiff(inner_rand_idx, val_idx_rel);

                X_tr_in = X_train(tr_idx_rel, :);
                y_tr_in = y_train(tr_idx_rel);
                X_val_in = X_train(val_idx_rel, :);
                y_val_in = y_train(val_idx_rel);

                % Training su Inner Train
                A_in = X_tr_in(y_tr_in == 1, :);
                B_in = X_tr_in(y_tr_in == -1, :);

                % Chiamata funzione locale di training per trovare z e x0
                [z_opt, x0_in] = train_sphere_separation(A_in, B_in, c_val, SIGMA);

                % Validazione
                preds = predict_sphere(X_val_in, x0_in, z_opt, SIGMA);
                acc = sum(preds == y_val_in) / length(y_val_in); %calcolo accuracy
                acc_accum = acc_accum + acc; %accumulo l'accuracy per la media
            end

            avg_acc = acc_accum / K_FOLD_INNER; % Media dell'accuracy sui 5 fold interni
            if avg_acc > best_acc_inner  % Se questa accuracy è la migliore finora
                best_acc_inner = avg_acc; % Aggiorna la migliore accuracy
                best_C = c_val; % Aggiorna il migliore C
            end
        end

        fprintf('  Best C: %f (Acc inner: %.2f%%)\n', best_C, best_acc_inner*100);

        % Salvo il best_C corrente da ritornare per il plot (simula comportamento script originale)
        best_C_last = best_C;

        % --- Training Finale sul Fold Outer corrente ---
        [z_final, x0_final] = train_sphere_separation(A_loc, B_loc, best_C, SIGMA);

        % --- Calcolo Metriche Training ---
        train_preds = predict_sphere(X_train, x0_final, z_final, SIGMA);
        
        % TP: Predetto +1, Reale +1
        TP_tr = sum(train_preds == 1 & y_train == 1);
        % TN: Predetto -1, Reale -1
        TN_tr = sum(train_preds == -1 & y_train == -1);
        % FP: Predetto +1, Reale -1
        FP_tr = sum(train_preds == 1 & y_train == -1);
        % FN: Predetto -1, Reale +1
        FN_tr = sum(train_preds == -1 & y_train == 1);
        
        results.train_acc(i) = (TP_tr + TN_tr) / length(y_train);
        
        if (TP_tr + FN_tr) > 0
            results.train_sens(i) = TP_tr / (TP_tr + FN_tr);
        else
            results.train_sens(i) = 0; % Evita divisione per zero
        end
        
        if (TN_tr + FP_tr) > 0
            results.train_spec(i) = TN_tr / (TN_tr + FP_tr);
        else
            results.train_spec(i) = 0;
        end
        
        % F-score = 2TP / (2TP + FP + FN)
        if (2*TP_tr + FP_tr + FN_tr) > 0
            results.train_fscore(i) = (2 * TP_tr) / (2 * TP_tr + FP_tr + FN_tr);
        else
            results.train_fscore(i) = 0;
        end

        % --- Calcolo Metriche Test ---
        test_preds = predict_sphere(X_test, x0_final, z_final, SIGMA);
        
        TP_te = sum(test_preds == 1 & y_test == 1);
        TN_te = sum(test_preds == -1 & y_test == -1);
        FP_te = sum(test_preds == 1 & y_test == -1);
        FN_te = sum(test_preds == -1 & y_test == 1);
        
        results.test_acc(i)    = (TP_te + TN_te) / length(y_test);
        
        if (TP_te + FN_te) > 0
            results.test_sens(i)   = TP_te / (TP_te + FN_te);
        else
            results.test_sens(i) = 0;
        end
        
        if (TN_te + FP_te) > 0
            results.test_spec(i)   = TN_te / (TN_te + FP_te);
        else
            results.test_spec(i) = 0;
        end
        
        if (2*TP_te + FP_te + FN_te) > 0
            results.test_fscore(i) = (2 * TP_te) / (2 * TP_te + FP_te + FN_te);
        else
            results.test_fscore(i) = 0;
        end

        fprintf('  Accuracy Outer Fold: %.2f%%\n', results.test_acc(i)*100);
    end
end
