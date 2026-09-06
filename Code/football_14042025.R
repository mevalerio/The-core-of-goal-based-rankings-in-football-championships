# Librerie
library(readxl)
library(stringi)
library(dplyr)
library(rstudioapi)

# Ottieni il path dello script attivo
script_path <- getActiveDocumentContext()$path
script_dir <- dirname(script_path)

# Cartella superiore (una directory sopra)
setwd(dirname(script_dir))

# Leggi il file Excel nella stessa directory
file_path <- file.path("Data/Footballdata_24.xlsx")
df <- read_excel(file_path, sheet = "Data")

# --- Pulizia della colonna Squadra ---

# 1. Normalizza caratteri unicode
df$Squadra <- stri_trans_general(df$Team, "Latin-ASCII")

# 2. Rimuove testo tra parentesi quadre
df$Squadra <- gsub("\\[.*?\\]", "", df$Squadra)

# 3. Elimina spazi iniziali e finali
df$Squadra <- trimws(df$Squadra)

# 4. Se la prima parola si ripete (es. "Roma Roma"), tieni metà
df$Squadra <- sapply(df$Squadra, function(team) {
  tokens <- strsplit(team, " ")[[1]]
  if (sum(tokens == tokens[1]) > 1) {
    return(paste(tokens[1:(length(tokens)/2)], collapse = " "))
  }
  return(team)
})

unique(df$Squadra)

# --- Estrazione del mese dalla colonna Data ---
# Assumendo formato "YYYY-MM-DD"
df$Mese <- as.integer(format(as.Date(df$Data), "%m"))

# --- Correzione punti negativi ---
df$Pt_adj <- NA
df$Pt_adj[df$Pt < 0] <- df$Pt[df$Pt < 0]
df$Pt[df$Pt < 0] <- 0

# Anteprima
print(head(df, 5))
