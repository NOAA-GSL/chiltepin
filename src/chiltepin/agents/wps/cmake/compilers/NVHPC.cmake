# SPDX-License-Identifier: Apache-2.0
# nvfortran, from WPS 4.7.0's "Linux x86_64, PGI compiler" stanza
set(WPS_DEFINITIONS "-D_UNDERSCORE -DBYTESWAP -DLINUX -DIO_NETCDF -DIO_BINARY -DIO_GRIB1 -DBIT32")
set(CHILTEPIN_WPS_FFLAGS "-byteswapio -O")
set(CHILTEPIN_WPS_CFLAGS "-O")
