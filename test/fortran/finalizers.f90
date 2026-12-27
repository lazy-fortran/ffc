! Final procedures: when an object is deallocated, assigned, goes out of scope or is intent(out)
module things
  implicit none
  type :: thing
    integer :: number = 0
  contains
    final :: end_thing, end_things
  end type thing
  type, extends(thing) :: big_thing
    integer :: more = 1
  contains
    final :: end_big_thing
  end type big_thing
  type :: part
    integer :: id = 5
  contains
    final :: end_part
  end type part
  type :: box
    type(part) :: parts(2)
    type(thing) :: one
    type(thing) :: many(3)
    integer, allocatable :: list(:)
  end type box
contains
  subroutine end_thing(this)
    type(thing), intent(inout) :: this
    print *, 'thing', this%number
  end subroutine end_thing
  subroutine end_things(these)
    type(thing), intent(inout) :: these(:)
    print *, 'things', size(these), these%number
  end subroutine end_things
  subroutine end_big_thing(this)
    type(big_thing), intent(inout) :: this
    print *, 'big thing', this%number, this%more
  end subroutine end_big_thing
  impure elemental subroutine end_part(this)
    type(part), intent(inout) :: this
    print *, 'part', this%id
  end subroutine end_part
  subroutine use_local()
    type(thing) :: a
    a%number = 1
    print *, 'leaving'
  end subroutine use_local
  subroutine use_lists()
    type(thing) :: list(2)
    list%number = [2, 3]
    print *, 'leaving lists'
  end subroutine use_lists
  subroutine use_parts()
    type(part) :: p(2)
    p%id = [6, 7]
    print *, 'leaving parts'
  end subroutine use_parts
  subroutine renew(a)
    type(thing), intent(out) :: a
    print *, 'new', a%number
    a%number = 12
  end subroutine renew
  subroutine use_box()
    type(box) :: b
    b%one%number = 8
    b%many%number = [1, 2, 3]
    allocate (b%list(2))
    print *, 'leaving box'
  end subroutine use_box
end module things
program finalizers
  use things
  implicit none
  type(thing), allocatable :: a, l(:)
  type(big_thing), allocatable :: b
  class(thing), allocatable :: c
  type(thing), pointer :: p
  type(thing) :: s, t
  call use_local()
  call use_lists()
  call use_parts()
  allocate (a)
  a%number = 4
  deallocate (a)
  allocate (l(2))
  deallocate (l)
  allocate (b)
  deallocate (b)
  allocate (big_thing :: c)
  c%number = 9
  deallocate (c)
  allocate (p)
  p%number = 10
  deallocate (p)
  s%number = 1
  t%number = 2
  s = t
  print *, 'assigned', s%number
  call renew(s)
  print *, s%number
  call use_box()
end program finalizers
