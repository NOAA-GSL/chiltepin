# SPDX-License-Identifier: Apache-2.0
# ifort, from WPS 4.7.0's "Linux x86_64, Intel Classic compilers" stanza
set(WPS_DEFINITIONS "-D_UNDERSCORE -DBYTESWAP -DLINUX -DIO_NETCDF -DIO_BINARY -DIO_GRIB1 -DBIT32")
set(CHILTEPIN_WPS_FFLAGS "-convert big_endian")
set(CHILTEPIN_WPS_CFLAGS "-w")
