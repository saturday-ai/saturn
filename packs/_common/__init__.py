"""Code the packs share. Not a pack: it is not in packs.PACKS, declares no toolkit and registers
no tool. A pack tool module imports what it needs from here.

  identifiers  find identifier-like text and columns, and mask what it finds (stdlib only)
  tables       read a CSV / TSV / XLSX a user named, and the one write path for a pack tool
               that writes a file (pandas: imported only by packs whose extra pulls it in)
  profile      what a data file holds, column by column, identifiers withheld (pandas)
"""
