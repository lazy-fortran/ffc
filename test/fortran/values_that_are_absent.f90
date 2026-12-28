! An allocatable or pointer without memory is an absent argument, also where the procedure takes a copy.
! The variable of an implied do in a transfer is the ordinary variable.
program values_that_are_absent
  implicit none
  type :: pair
    integer :: a = 1, b = 2
  end type
  type :: record
    complex, allocatable :: z
    real(16), pointer :: q => null()
  end type
  integer, allocatable :: i
  complex, allocatable :: z
  real(16), pointer :: q
  type(pair), allocatable :: p
  type(record) :: r
  integer :: k, list(3) = [4, 5, 6]
  nullify (q)
  call show(i, z, q, p)
  call show(z=r%z, q=r%q)
  allocate (i, z, q, p, r%z, r%q)
  i = 3; z = (1, 2); q = 0.5_16; r%z = 2*z; r%q = 0.25_16
  call show(i, z, q, p)
  call show(z=r%z, q=r%q)
  print *, i, z, p%a
  k = 7
  print *, (list(k), k = 1, 3)
  print *, k
contains
  subroutine show(i, z, q, p)
    integer, value, optional :: i
    complex, value, optional :: z
    real(16), value, optional :: q
    type(pair), value, optional :: p
    print *, present(i), present(z), present(q), present(p)
    if (present(i)) i = i + 1
    if (present(z)) then
      z = z + 1
      print *, z
    end if
    if (present(q)) then
      q = q*2
      print *, q
    end if
    if (present(p)) p%a = 9
  end subroutine
end program
