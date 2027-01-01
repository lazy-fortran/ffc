! A scalar pointer or allocatable component is only an address in memory. A procedure that gets such a component itself can change
! what it points to, also by way of a component of a component.
module trees
  use, intrinsic :: iso_c_binding, only: c_ptr, c_loc, c_f_pointer
  implicit none
  type :: tree
    integer :: key = 0
    type(tree), pointer :: left => null(), right => null()
  end type tree
  type :: chain
    integer :: number = 0
    type(chain), allocatable :: next
  end type chain
  type :: mixed
    real(8), pointer :: x => null()
    integer, allocatable :: n
    complex, allocatable :: z
    character(len=:), allocatable :: text
    class(tree), allocatable :: other
    type(tree), allocatable :: own
  end type mixed
  integer :: ended = 0
  type :: ending
    integer :: n = 0
  contains
    final :: finish
  end type ending
  type :: owner
    type(ending), allocatable :: part
  end type owner
contains
  impure elemental subroutine finish(e)
    type(ending), intent(inout) :: e
    ended = ended + 1
    e%n = -1
  end subroutine finish

  recursive subroutine insert(t, key)
    type(tree), pointer, intent(inout) :: t
    integer, intent(in) :: key
    if (.not. associated(t)) then
      allocate (t)
      t%key = key
    else if (key < t%key) then
      call insert(t%left, key)
    else
      call insert(t%right, key)
    end if
  end subroutine insert

  recursive function depth(t) result(d)
    type(tree), pointer, intent(in) :: t
    integer :: d
    d = 0
    if (associated(t)) d = 1 + max(depth(t%left), depth(t%right))
  end function depth

  subroutine for_c(n) bind(c)
    integer, allocatable, optional, intent(inout) :: n
    if (present(n)) n = n + 7
  end subroutine for_c

  subroutine pass_on(n)                              ! what is absent here is absent there
    integer, allocatable, optional, intent(inout) :: n
    call for_c(n)
  end subroutine pass_on

  recursive subroutine give_back(t)
    type(tree), pointer :: t
    if (.not. associated(t)) return
    call give_back(t%left)
    call give_back(t%right)
    deallocate (t)
  end subroutine give_back

  recursive subroutine append(c, n)
    type(chain), allocatable, intent(inout) :: c
    integer, intent(in) :: n
    if (allocated(c)) then
      call append(c%next, n)
    else
      allocate (c)
      c%number = n
    end if
  end subroutine append

  recursive function sum_of(c) result(s)
    type(chain), intent(in) :: c
    integer :: s
    s = c%number
    if (allocated(c%next)) s = s + sum_of(c%next)
  end function sum_of

  subroutine clear(n)
    integer, allocatable, intent(out) :: n
  end subroutine clear

  function leftmost(t) result(p)
    type(tree), pointer, intent(in) :: t
    type(tree), pointer :: p
    p => t
    do while (associated(p%left))
      p => p%left
    end do
  end function leftmost

  subroutine optional_value(n, answer)
    integer, optional, intent(in) :: n
    integer, intent(out) :: answer
    answer = -1
    if (present(n)) answer = n
  end subroutine optional_value

  subroutine swap(a, b)
    type(tree), pointer :: a, b
    type(tree), pointer :: c
    c => a
    a => b
    b => c
  end subroutine swap

  subroutine change_beside(p, t)                     ! the component changes by its own name, not by the dummy argument
    type(tree), pointer :: p
    type(tree), target :: t
    if (associated(p)) t%left => t%right
  end subroutine change_beside
end module trees

program pointer_components
  use trees
  implicit none
  type(tree), pointer :: root
  type(tree), target :: a, b
  type(chain), allocatable :: list, copy, rest
  type(mixed) :: m, k
  type(mixed), allocatable :: many(:)
  type(owner) :: w
  type(tree) :: nodes(3) = [tree(1), tree(2), tree(3)]
  type(c_ptr) :: address
  integer :: i, n, status
  integer, parameter :: keys(9) = [5, 2, 8, 1, 3, 7, 9, 4, 6]
  real(8), target :: x
  real(8), pointer :: y

  if (storage_size(a) /= 3*64) error stop 'a component is not only an address'
  nullify (root)
  do i = 1, size(keys)
    call insert(root, keys(i))
  end do
  if (depth(root) /= 4 .or. root%left%right%right%key /= 4) error stop 'insert'
  root%left%left%left => leftmost(root%right)
  if (root%left%left%left%key /= 6) error stop 'function'
  nullify (root%left%left%left)
  call swap(root%left, root%right)
  if (root%left%key /= 8 .or. root%right%key /= 2) error stop 'swap'
  call give_back(root%left)
  if (associated(root%left) .or. .not. associated(root%right)) error stop 'give_back'
  call give_back(root)
  if (associated(root)) error stop 'root'

  a%right => b
  b%key = 7
  a%left => a
  call change_beside(a%left, a)
  if (a%left%key /= 7) error stop 'change_beside'
  if (.not. associated(a%left, a%right) .or. associated(a%left, a)) error stop 'associated'

  do i = 1, 5
    call append(list, i)
  end do
  if (sum_of(list) /= 15) error stop 'append'
  do i = 1, 5                                        ! not copy = list, which gfortran 16 does not do completely
    call append(copy, i)
  end do
  deallocate (list%next%next)
  if (sum_of(list) /= 3 .or. sum_of(copy) /= 15) error stop 'copy'
  call move_alloc(copy%next, rest)
  if (allocated(copy%next) .or. sum_of(rest) /= 14) error stop 'move_alloc'
  call move_alloc(rest, list%next%next)
  if (sum_of(list) /= 17) error stop 'move_alloc to a component'

  x = 1.5_8
  m%x => x
  m%n = 3
  m%z = (1, 2)
  m%text = 'text'
  allocate (tree :: m%other)
  allocate (m%own)
  m%own%key = 4
  k = m
  k%x = 2.5_8
  k%n = k%n + 1
  k%own%key = 5
  if (x /= 2.5_8 .or. m%n /= 3 .or. k%n /= 4 .or. k%z /= (1, 2) .or. k%text /= 'text' .or. m%own%key /= 4) error stop 'mixed'
  call optional_value(m%n, n)
  if (n /= 3) error stop 'present'
  call clear(m%n)
  if (allocated(m%n)) error stop 'intent (out)'
  call optional_value(m%n, n)
  if (n /= -1) error stop 'absent'
  allocate (m%n, source=12, stat=status)
  allocate (m%n, stat=status)
  if (status == 0 .or. m%n /= 12) error stop 'stat'
  m%x => null()
  address = c_loc(x)
  call c_f_pointer(address, m%x)
  y => m%x
  if (m%x /= 2.5_8) error stop 'c_f_pointer'
  allocate (many(3), source=m)
  many(2)%n = 1
  if (many(1)%n + many(2)%n + many(3)%n /= 25) error stop 'array'
  k = mixed(y, 7, null(), 'new', null(), tree(3))
  if (k%n /= 7 .or. allocated(k%z) .or. k%own%key /= 3 .or. .not. associated(k%x, x)) error stop 'constructor'

  forall (i=1:3) nodes(i)%left => a%left
  if (nodes(3)%left%key /= 7) error stop 'forall'
  allocate (w%part)
  w = owner(ending(3))
  deallocate (w%part)
  if (ended < 2) error stop 'final'
  m%n = 0
  call pass_on()
  call pass_on(m%n)
  call pass_on(m%n)
  if (m%n /= 14) error stop 'bind(c)'
  print '(a)', 'fine'
end program pointer_components
