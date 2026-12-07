# SPDX-License-Identifier: Apache-2.0
# Cray ftn, from WPS 4.7.0's "Cray XE/XC CLE/Linux x86_64, Cray compiler" stanza
set(WPS_DEFINITIONS "-D_UNDERSCORE -DBYTESWAP -DLINUX -DIO_NETCDF -DIO_BINARY -DIO_GRIB1 -DBIT32")
set(CHILTEPIN_WPS_FFLAGS "-N255 -h byteswapio")
set(CHILTEPIN_WPS_CFLAGS "-O2")
