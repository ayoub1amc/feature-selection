pkgs <- c("shiny","bslib","ggplot2","dplyr","tidyr","DT","jsonlite","reticulate")
manq <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(manq)) stop("Installez : install.packages(c(", paste0('"', manq, '"', collapse = ", "), "))")
invisible(lapply(pkgs, library, character.only = TRUE))

# Tables DT côté client : aucun aller-retour JSON avec le serveur
renderDT <- function(expr, ...) {
  f <- substitute(expr)
  DT::renderDT(f, server = FALSE, env = parent.frame(), quoted = TRUE, ...)
}
options(shiny.error = function() print(sys.calls()))  # affiche la pile d'appels dans la console R

options(shiny.maxRequestSize = 1024 * 1024^2)  # limite d'upload : 1 Go (défaut Shiny : 5 Mo)
mods <- c("numpy","pandas","sklearn")
if (!reticulate::py_available(initialize = FALSE)) {
  if (nzchar(Sys.getenv("RETICULATE_PYTHON"))) {
    reticulate::use_python(Sys.getenv("RETICULATE_PYTHON"), required = TRUE)
  } else {
    reticulate::py_require(packages = c("numpy","pandas","scikit-learn"))
  }
}
if (!all(vapply(mods, reticulate::py_module_available, logical(1))))
  stop("Modules Python manquants. Redémarrez R (Session > Restart R), puis relancez l'application.")
reticulate::source_python("optimizer_engine.py")

COL <- c("#e11d48","#0284c7","#16a34a")
F_OPT <- "scale_history_opt.csv"; F_ML <- "scale_history_ml.csv"
load_csv <- function(f) tryCatch(if (file.exists(f)) read.csv(f, stringsAsFactors = FALSE, encoding = "UTF-8", check.names = FALSE) else data.frame(), error = function(e) data.frame())
pal <- function(x) {
  k <- distinct(data.frame(m = as.character(x))) |> pull(m)
  i <- ifelse(startsWith(k, "Exacte"), 1, ifelse(startsWith(k, "Heur"), 2, 3))
  c(setNames(COL[i], k), "Avant" = "#9aa5b1", "Avant (Baseline)" = "#9aa5b1", "Après (Solution optimale)" = "#198754")
}
vec <- function(x) as.character(unlist(x, use.names = FALSE))
tab <- function(d) datatable(d, rownames = FALSE, options = list(dom = "tp", scrollX = TRUE))
badges <- function(x) lapply(vec(x), function(v) span(class = "badge bg-secondary me-1", v))
th <- theme_minimal(base_size = 13) + theme(legend.position = "bottom", legend.title = element_blank())

ui <- page_sidebar(
  title = "Sélection de variables", fillable = FALSE, theme = bs_theme(version = 5, primary = "#1f4e79"),
  sidebar = sidebar(fileInput("file", "Fichier CSV", accept = ".csv"), uiOutput("cible"),
                    actionButton("go", "Lancer l'analyse", class = "btn-primary"),
                    actionButton("vider", "Vider l'historique Passage à l'échelle", class = "btn-sm btn-outline-secondary")),
  navset_card_tab(
    nav_panel("1. Avant l'optimisation", uiOutput("kpi"), plotOutput("p_base"), DTOutput("t_base"),
              h5("Journal du nettoyage"), DTOutput("journal"), h5("Données d'entraînement préparées"), DTOutput("apercu")),
    nav_panel("2. Optimisation", h5("Chaque algorithme et sa solution"), uiOutput("cartes"),
              h5("Solution Optimale"), uiOutput("best"), h5("Comparaison entre les algorithmes"),
              DTOutput("t_algo"),
              plotOutput("g_k", height = "380px"), plotOutput("g_acc", height = "380px"), plotOutput("g_t", height = "380px"), plotOutput("conv", height = "420px")),
    nav_panel("3. Après l'optimisation", uiOutput("banniere"),
              selectInput("met", "Métrique", c("Précision (%)", "F1-score (%)", "Temps Train (ms)")),
              plotOutput("bars"), DTOutput("t_apres"),
              h5("Vérification du jeu de Test filtré"), textOutput("txt_prev"), DTOutput("t_prev")),
    nav_panel("4. Passage à l'échelle",
              h5("Résultats après l'optimisation"), plotOutput("m_acc"), plotOutput("m_f1"), plotOutput("m_ms"), plotOutput("m_k"),
              h5("Historique Optimisation"), DTOutput("t_hopt"), downloadButton("csv_opt", "Exporter CSV Optimisation"),
              h5("Historique Après ML"), DTOutput("t_hml"), downloadButton("csv_ml", "Exporter CSV Après ML"))
  )
)

server <- function(input, output, session) {
  res <- reactiveVal(NULL); info <- reactiveVal(NULL); rv <- reactiveValues(opt = load_csv(F_OPT), ml = load_csv(F_ML))
  chemin <- function() normalizePath(input$file$datapath, winslash = "/")
  fail <- function(e) showNotification(conditionMessage(e), type = "error", duration = 15)
  R <- reactive(req(res()))
  
  observeEvent(input$file, {
    res(NULL); info(NULL)
    tryCatch(info(inspect_csv(chemin())), error = fail)
  })
  output$cible <- renderUI({
    i <- req(info())
    ok <- nzchar(i$cible)
    tagList(p(if (ok) paste("Cible détectée :", i$cible) else "Aucune cible de classification détectée."),
            selectInput("y", "Variable cible y", vec(i$colonnes), selected = if (ok) i$cible else vec(i$colonnes)[1]))
  })
  observeEvent(input$vider, {
    rv$opt <- data.frame(); rv$ml <- data.frame()
    unlink(c(F_OPT, F_ML))
  })
  keep <- function(d, lab) if (nrow(d)) d[d$Dataset_Label != lab, , drop = FALSE] else d
  save_hist <- function(r) {
    m <- as.data.frame(r$methodes); cp <- as.data.frame(r$comparaison); b <- as.data.frame(r$baseline)
    D <- as.integer(r$D); ds <- tools::file_path_sans_ext(input$file$name)
    lab <- sprintf("%s (D=%d)", ds, D)
    rid <- max(c(0, suppressWarnings(as.numeric(rv$opt$Run_ID)), suppressWarnings(as.numeric(rv$ml$Run_ID))), na.rm = TRUE) + 1
    now <- format(Sys.time(), "%Y-%m-%d %H:%M:%S")
    o <- data.frame(Run_ID = rid, Date_Run = now, Dataset = ds, Dataset_Label = lab, D = D,
                    Algorithme = as.character(m$methode), k = as.integer(m$k), Reduction_pct = as.numeric(m$reduction),
                    Precision_val_pct = as.numeric(m$precision_val), Temps_s = as.numeric(m$temps_s),
                    Evaluations = as.integer(m$evals), stringsAsFactors = FALSE)
    a <- cp[as.character(cp$methode) == r$optimale, ]
    k <- as.integer(m$k[match(r$optimale, m$methode)])
    pa <- 100 * mean(as.numeric(a$accuracy_apres)); pb <- 100 * mean(as.numeric(b$accuracy))
    l <- data.frame(Run_ID = rid, Date_Run = now, Dataset = ds, Dataset_Label = lab, D = D, k = c(D, k),
                    Phase = c("Avant (Baseline)", "Après (Solution optimale)"), Precision_pct = c(pb, pa),
                    F1_pct = 100 * c(mean(as.numeric(b$f1)), mean(as.numeric(a$f1_apres))),
                    Temps_train_ms = c(mean(as.numeric(b$temps_ms)), mean(as.numeric(a$temps_ms_apres))),
                    Delta_Precision_pts = c(0, pa - pb), stringsAsFactors = FALSE)
    rv$opt <- bind_rows(keep(rv$opt, lab), o); rv$ml <- bind_rows(keep(rv$ml, lab), l)
    write.csv(rv$opt, F_OPT, row.names = FALSE, fileEncoding = "UTF-8")
    write.csv(rv$ml, F_ML, row.names = FALSE, fileEncoding = "UTF-8")
  }
  
  observeEvent(input$go, {
    req(input$file, info(), input$y)
    res(NULL)
    tryCatch(withProgress(message = "Analyse en cours", value = 0.3, {
      out <- normalizePath(tempfile(fileext = ".json"), winslash = "/", mustWork = FALSE)
      run_pipeline(chemin(), input$y, out)
      txt <- paste(readLines(out, encoding = "UTF-8", warn = FALSE), collapse = "\n")
      if (!(is.character(txt) && length(txt) == 1L && !is.na(txt) && nzchar(txt))) stop("Réponse Python vide.")
      r <- fromJSON(txt, simplifyDataFrame = TRUE, simplifyMatrix = FALSE)
      res(r)
      m <- r$methodes
      cp <- r$comparaison
      tryCatch(save_hist(r), error = function(e) showNotification(paste("Historique :", conditionMessage(e)), type = "error", duration = 15))
    }), error = fail)
  })
  
  output$kpi <- renderUI({
    r <- R()
    box <- function(t, v) value_box(t, v)
    layout_column_wrap(width = "180px", box("Lignes (brut → propre)", paste(r$lignes_brut, "→", r$lignes)),
                       box("Variables D", r$D), box("Espace 2^D", sprintf("10^%.1f", r$D * log10(2))),
                       box("Train / Test", paste(r$train, "/", r$test)), box("Cible", r$cible))
  })
  output$p_base <- renderPlot({
    b <- R()$baseline
    d <- bind_rows(data.frame(modele = b$modele, mesure = "Précision", v = 100 * b$accuracy),
                   data.frame(modele = b$modele, mesure = "F1-score", v = 100 * b$f1))
    ggplot(d, aes(modele, v, fill = mesure)) + geom_col(position = "dodge") + labs(x = NULL, y = "%") + th
  })
  output$t_base <- renderDT(tab(R()$baseline) |> formatRound(c("accuracy","f1"), 4) |> formatRound("temps_ms", 1))
  output$journal <- renderDT(tab(R()$journal))
  output$apercu <- renderDT(tab(R()$apercu))
  
  output$cartes <- renderUI({
    m <- R()$methodes
    do.call(layout_columns, c(list(col_widths = c(4,4,4)), lapply(seq_len(nrow(m)), function(i)
      card(card_header(m$methode[i]), p(strong(m$statut[i])),
           p(sprintf("Variables : %d / %d, réduction : %.1f %%", m$k[i], R()$D, m$reduction[i])),
           p(sprintf("Précision validation : %.2f %%, temps : %.2f s", m$precision_val[i], m$temps_s[i])),
           p(m$note[i]), div(badges(m$variables[[i]]))))))
  })
  output$best <- renderUI({
    m <- R()$methodes
    i <- match(R()$optimale, m$methode)
    card(class = "border-success border-3", card_header(class = "bg-success text-white", m$methode[i]),
         p(sprintf("Gardées : %d, éliminées : %d, réduction : %.1f %%", m$k[i], R()$D - m$k[i], m$reduction[i])),
         p(sprintf("Précision validation : %.2f %%, temps : %.2f s", m$precision_val[i], m$temps_s[i])),
         div(badges(m$variables[[i]])))
  })
  output$t_algo <- renderDT({
    d <- R()$methodes[, c("methode","statut","k","reduction","precision_val","temps_s")]
    names(d) <- c("Algorithme","Statut","Variables","Réduction (%)","Précision val. (%)","Temps (s)")
    tab(d) |> formatRound(4:6, 2)
  })
  m2 <- reactive({ m <- as.data.frame(R()$methodes); m$methode <- factor(m$methode, levels = m$methode); m })
  bar2 <- function(m, v, lab, ylab) ggplot(data.frame(a = m$methode, v = v, lab = lab), aes(a, v, fill = a)) +
    geom_col(width = 0.6) + geom_text(aes(label = lab), vjust = -0.5, size = 4.5) +
    scale_fill_manual(values = pal(m$methode)) + scale_x_discrete(labels = scales::label_wrap(16)) +
    labs(x = NULL, y = ylab) + th + theme(legend.position = "none", plot.margin = margin(25, 10, 5, 10))
  output$g_k <- renderPlot({
    m <- m2(); D <- R()$D
    bar2(m, m$k, sprintf("%d (-%.0f %%)", m$k, m$reduction), "Variables gardées (k)") +
      geom_hline(yintercept = D, linetype = "dashed") + annotate("text", x = 0.5, y = D, label = paste("D =", D), vjust = -0.6, hjust = 0) +
      scale_y_continuous(expand = expansion(mult = c(0, 0.2)))
  })
  output$g_acc <- renderPlot({
    m <- m2(); v <- as.numeric(m$precision_val)
    bar2(m, v, sprintf("%.2f %%", v), "Précision sur validation (%)") +
      coord_cartesian(ylim = c(min(v) - 2, min(100, max(v) + 2)), clip = "off")
  })
  output$g_t <- renderPlot({
    m <- m2(); v <- pmax(as.numeric(m$temps_s), 1e-4)
    bar2(m, v, sprintf("%.3f s", v), "Temps d'exécution (s, log10)") + scale_y_log10(expand = expansion(mult = c(0, 0.6)))
  })
  output$conv <- renderPlot({
    m <- m2()
    d <- bind_rows(lapply(seq_len(nrow(m)), function(i) {
      v <- as.numeric(unlist(m$courbe[[i]]))
      data.frame(Algo = as.character(m$methode[i]), x = 100 * seq_along(v) / length(v), v = v)
    }))
    ggplot(d, aes(x, v, colour = Algo)) + geom_line(linewidth = 1.6) + geom_point(size = 2.8) +
      scale_colour_manual(values = pal(d$Algo)) + scale_x_continuous(limits = c(0, 100)) +
      labs(x = "Progression de l'algorithme (%)", y = "Précision validation (%)") + th
  })
  
  output$banniere <- renderUI({
    r <- R(); d <- as.data.frame(r$comparaison); d <- d[as.character(d$methode) == r$optimale, ]
    b <- d[order(-d$accuracy_apres, -d$f1_apres), ][1, ]
    div(class = "alert alert-success", sprintf("Meilleure combinaison sur le Test : %s avec %s | Précision %.2f %% (Δ vs Avant %+.2f pts), F1 %.2f %%, k / D = %d / %d",
                                               b$modele, r$optimale, 100 * b$accuracy_apres, 100 * (b$accuracy_apres - b$accuracy_avant), 100 * b$f1_apres, as.integer(b$k), as.integer(r$D)))
  })
  output$txt_prev <- renderText({
    r <- R(); p <- as.data.frame(r$test_opt_preview)
    paste0(ncol(p) - 1, " variable(s) du Test, identiques à la sélection de la Solution Optimale (", r$optimale, ").")
  })
  output$t_prev <- renderDT(tab(as.data.frame(R()$test_opt_preview)))
  output$bars <- renderPlot({
    d <- R()$comparaison
    k <- switch(input$met, "Précision (%)" = "accuracy", "F1-score (%)" = "f1", "temps_ms")
    f <- if (k == "temps_ms") 1 else 100
    av <- distinct(d, modele, .keep_all = TRUE)
    l <- bind_rows(data.frame(modele = av$modele, methode = "Avant", v = f * av[[paste0(k, "_avant")]]),
                   data.frame(modele = d$modele, methode = d$methode, v = f * d[[paste0(k, "_apres")]]))
    l$methode <- factor(l$methode, levels = c("Avant", unique(d$methode)))
    ggplot(l, aes(modele, v, fill = methode)) + geom_col(position = "dodge") +
      scale_fill_manual(values = pal(d$methode)) + labs(x = NULL, y = input$met) + th
  })
  output$t_apres <- renderDT({
    d <- R()$comparaison
    t <- data.frame("Modèle" = d$modele, Algorithme = d$methode,
                    "Précision avant (%)" = 100 * d$accuracy_avant, "Précision après (%)" = 100 * d$accuracy_apres,
                    "Δ Précision (pts)" = 100 * (d$accuracy_apres - d$accuracy_avant),
                    "F1 après (%)" = 100 * d$f1_apres, "Δ F1 (pts)" = 100 * (d$f1_apres - d$f1_avant), check.names = FALSE)
    tab(t) |> formatRound(3:7, 2)
  })
  
  nonvide <- function(d) { shiny::validate(shiny::need(nrow(d) > 0, "Historique vide : lancez une analyse.")); d }
  OPT <- reactive({
    d <- nonvide(rv$opt); d$D <- as.integer(d$D); d$Temps_s <- pmax(as.numeric(d$Temps_s), 1e-4)
    d$Evaluations <- pmax(as.numeric(d$Evaluations), 1); d$Reduction_pct <- as.numeric(d$Reduction_pct)
    d$Algorithme <- as.character(d$Algorithme); d$Dataset_Label <- factor(d$Dataset_Label, levels = unique(d$Dataset_Label[order(d$D)])); d
  })
  ML <- reactive({
    d <- nonvide(rv$ml); d$D <- as.integer(d$D); d$Dataset_Label <- factor(d$Dataset_Label, levels = unique(d$Dataset_Label[order(d$D)]))
    d$Phase <- factor(d$Phase, levels = c("Avant (Baseline)", "Après (Solution optimale)")); d
  })
  grp <- function(col, ylab, dig = 1, delta = FALSE) {
    d <- ML(); d$v <- as.numeric(d[[col]]); d$lab <- sprintf(paste0("%.", dig, "f"), d$v)
    if (delta) d$lab <- ifelse(d$Phase == "Avant (Baseline)", d$lab, sprintf("%s (%+.1f pts)", d$lab, as.numeric(d$Delta_Precision_pts)))
    ggplot(d, aes(Dataset_Label, v, fill = Phase)) + geom_col(position = position_dodge(0.8), width = 0.7) +
      geom_text(aes(label = lab), position = position_dodge(0.8), vjust = -0.4, size = 3.5) +
      scale_fill_manual(values = pal(character(0))) + scale_y_continuous(expand = expansion(mult = c(0, 0.2))) + labs(x = NULL, y = ylab) + th
  }
  output$m_acc <- renderPlot(grp("Precision_pct", "Précision moyenne ML (%)", 1, TRUE))
  output$m_f1 <- renderPlot(grp("F1_pct", "F1-score moyen ML (%)"))
  output$m_ms <- renderPlot(grp("Temps_train_ms", "Temps d'entraînement ML moyen (ms)"))
  output$m_k <- renderPlot(grp("k", "Nombre de variables (D avant, k après)", 0))
  output$t_hopt <- renderDT(tab(nonvide(rv$opt)))
  output$t_hml <- renderDT(tab(nonvide(rv$ml)))
  output$csv_opt <- downloadHandler("passage_echelle_optimisation.csv", function(f) write.csv(rv$opt, f, row.names = FALSE, fileEncoding = "UTF-8"))
  output$csv_ml <- downloadHandler("passage_echelle_apres_ml.csv", function(f) write.csv(rv$ml, f, row.names = FALSE, fileEncoding = "UTF-8"))
}

shinyApp(ui, server)