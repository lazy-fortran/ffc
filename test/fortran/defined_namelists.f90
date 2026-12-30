! namelists with types that procedures of the program read and write. gfortran writes class arrays wrongly and cannot read arrays
module m
  implicit none
  type :: t
    character :: c
    integer :: d
  contains
    procedure :: w
    generic :: write(formatted) => w
    procedure :: r
    generic :: read(formatted) => r
  end type t
  type, extends(t) :: e
    integer :: k = 7
  contains
    procedure :: w => we
  end type
  type :: o
    integer :: i
    type(t) :: x
    real :: z
  end type
contains
  subroutine w(dtv, unit, iotype, v_list, iostat, iomsg)
    class(t), intent(in) :: dtv
    integer, intent(in) :: unit, v_list(:)
    character(*), intent(in) :: iotype
    integer, intent(out) :: iostat
    character(*), intent(inout) :: iomsg
    write(unit,'(a1,i2)', iostat=iostat, iomsg=iomsg) dtv%c, dtv%d
  end subroutine
  subroutine we(dtv, unit, iotype, v_list, iostat, iomsg)
    class(e), intent(in) :: dtv
    integer, intent(in) :: unit, v_list(:)
    character(*), intent(in) :: iotype
    integer, intent(out) :: iostat
    character(*), intent(inout) :: iomsg
    write(unit,'(a1,i2,i2)', iostat=iostat, iomsg=iomsg) dtv%c, dtv%d, dtv%k
  end subroutine
  subroutine r(dtv, unit, iotype, v_list, iostat, iomsg)
    class(t), intent(inout) :: dtv
    integer, intent(in) :: unit, v_list(:)
    character(*), intent(in) :: iotype
    integer, intent(out) :: iostat
    character(*), intent(inout) :: iomsg
    read(unit,'(a1,i2)', iostat=iostat, iomsg=iomsg) dtv%c, dtv%d
  end subroutine
end module
program p
  use m
  implicit none
  type(t) :: a, b(2,3)
  type(o) :: v, u(2)
  class(t), allocatable :: q, qq(:)
  integer :: i, j
  namelist /n/ i, a, b, j, v, u, q, qq
  namelist /g/ i, a, b, j
  i = 1; j = 2
  a = t('a', 1)
  b = t('b', 2)
  b(2,2)%c = 'z'
  v = o(5, a, 2.5)
  u = v
  u(2)%i = 6
  allocate (q, source=e('q', 4, 5))
  allocate (qq(3), source=e('r', 4, 5))
  write (*, n)
  open (10, status='scratch')
  write (10, g)
  rewind 10
  a%c = '?'
  b%c = '?'
  j = 0
  read (10, g)
  print *, a%c, a%d, j
  print *, b%c
  close (10)
  open (10, status='scratch')
  write (10, '(a)') '&g', ' b(2,1)=k 3', ' b(:,3)=l 5, m 6', ' a = c 9 j=3 b(1,1)=p 4,q 5,/'
  rewind 10
  read (10, g, iostat=i)
  print *, i
  print *, a%c, a%d, j
  print *, b%c, b%d
end program
