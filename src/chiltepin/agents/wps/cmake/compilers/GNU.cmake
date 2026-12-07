# SPDX-License-Identifier: Apache-2.0
# gfortran, from WPS 4.7.0's "Linux x86_64, gfortran" stanza
set(WPS_DEFINITIONS "-D_UNDERSCORE -DBYTESWAP -DLINUX -DIO_NETCDF -DBIT32 -DNO_SIGNAL")
set(CHILTEPIN_WPS_FFLAGS "-O -fconvert=big-endian -frecord-marker=4")
set(CHILTEPIN_WPS_CFLAGS "")
