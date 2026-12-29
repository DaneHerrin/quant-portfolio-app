# Manual Ken French files

If the app can't download the factor files (for example on a network that blocks
the Dartmouth site), download them yourself from the Ken French data library and
put them in this folder. The app uses files here before trying the internet.

You need these four, either as the .zip files exactly as downloaded or as the
.CSV inside each zip:

- F-F_Research_Data_Factors_CSV.zip (monthly Fama-French 3 factors)
- F-F_Momentum_Factor_CSV.zip (monthly momentum)
- F-F_Research_Data_Factors_daily_CSV.zip (daily 3 factors)
- F-F_Momentum_Factor_daily_CSV.zip (daily momentum)

Files here don't update themselves, so replace them when you want newer months.
To keep them somewhere else, set QUANTAPP_FRENCH_DIR to that folder.
