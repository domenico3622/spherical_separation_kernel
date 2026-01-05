function plot_sphere_3d(A_full, B_full, best_C, SIGMA)
    % =========================================================================
    % 4. Visualizzazione 3D Finale (Sfera di Separazione) SI PUO TOGLIERE !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    % =========================================================================
    fprintf('\nCreazione grafico 3D finale sul dataset completo...\n');

    % Addestramento finale su tutto il dataset per visualizzazione
    % Usiamo l'ultimo best_C trovato o ricalcoliamo (qui usiamo l'ultimo per semplicità)
    [z_vis, x0_vis] = train_sphere_separation(A_full, B_full, best_C, SIGMA);

    % Visualizza
    figure('Name', 'Spherical Separation 3D', 'NumberTitle', 'off');
    hold on; grid on; axis equal;
    xlabel('X'); ylabel('Y'); zlabel('Z');

    % 1. Plot dei Punti
    scatter3(A_full(:,1), A_full(:,2), A_full(:,3), 40, 'b', 'filled', 'o', 'DisplayName', 'Set A (+1)');
    scatter3(B_full(:,1), B_full(:,2), B_full(:,3), 40, 'r', 'x', 'LineWidth', 2, 'DisplayName', 'Set B (-1)');

    % 2. Plot del Centro x0
    plot3(x0_vis(1), x0_vis(2), x0_vis(3), 'k+', 'MarkerSize', 15, 'LineWidth', 3, 'DisplayName', 'Centro Sfera x0');

    % 3. Calcolo e Plot della Sfera
    % La frontiera è definita da: 2 - 2*exp(-R^2 / (2*sigma^2)) = z
    % Invertendo la formula per trovare R:
    if z_vis < 2
        arg_log = 1 - (z_vis / 2);
        if arg_log > 0
            Radius = sqrt(-2 * SIGMA^2 * log(arg_log));

            % Generazione mesh sfera
            [sx, sy, sz] = sphere(50);
            sx = sx * Radius + x0_vis(1);
            sy = sy * Radius + x0_vis(2);
            sz = sz * Radius + x0_vis(3);

            % Disegno superficie trasparente
            surf(sx, sy, sz, 'FaceColor', 'g', 'FaceAlpha', 0.2, 'EdgeColor', 'none', 'DisplayName', 'Decision Boundary');
            fprintf('Raggio della sfera calcolato: %.4f\n', Radius);
        else
            warning('Argomento logaritmo non valido. Impossibile disegnare sfera.');
        end
    else
        warning('Valore di z troppo alto (%f). La sfera non è definita nello spazio reale.', z_vis);
    end

    legend('Location', 'best');
    title(sprintf('Separazione Sferica (C=%.2f, \\sigma=%.1f, z=%.4f)', best_C, SIGMA, z_vis));
    view(3); % Vista 3D standard
    hold off;
end
