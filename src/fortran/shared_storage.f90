! Variables that share memory by common and equivalence. Those that touch each other are a group: data, or local memory if none of them
! is saved. The objects of a common block follow each other without gaps, as the standard says.
module shared_storage
  use, intrinsic :: iso_fortran_env, only: int64
  use fortran_tokens, only: token
  use messages, only: reject
  use tree, only: node
  use rule_numbers, only: r_execution_part, r_common_stmt, r_common_block_object, r_equivalence_stmt
  use symbols, only: symbol, symbols_used
  use fortran_layout, only: storage, group, groups, group_limit, open_storage, find_place, variable_bytes, new_name, alignment_of, &
                            is_box
  use messages, only: packs_commons
  implicit none
  private
  public :: find_groups, blocks, block_name, block_first

  integer, allocatable :: root(:)                    ! of a tree of variables that belong together. 0: the variable itself
  integer(int64), allocatable :: distance(:)         ! of the variable behind its root

  integer, parameter :: block_limit = 2000, position_limit = 20000
  integer :: block_name(block_limit), block_first(block_limit), blocks                    ! first: a variable at its beginning
  integer :: position_scope(position_limit), position_block(position_limit), positions
  integer(int64) :: position(position_limit)         ! where the next object of this scope stands in the block

contains

  subroutine find_groups(program)                    ! the sizes of types are known
    integer, intent(in) :: program
    integer :: s
    allocate (root(symbols_used), distance(symbols_used))
    do s = 1, symbols_used
      root(s) = 0
      distance(s) = 0
    end do
    blocks = 0
    positions = 0
    call open_storage()
    call visit(program)
    call number_groups()
  end subroutine find_groups

  recursive subroutine visit(n)                      ! all declarations
    integer, intent(in) :: n
    integer :: child
    if (node(n)%kind == r_equivalence_stmt) then
      call join_sets(n)
    else if (node(n)%kind == r_common_stmt) then
      call add_common(n)
    else if (node(n)%kind /= r_execution_part) then
      child = node(n)%child
      do while (child > 0)
        call visit(child)
        child = node(child)%next
      end do
    end if
  end subroutine visit

  subroutine join_sets(n)                            ! equivalence (a(3), b, c), (d, e)
    integer, intent(in) :: n
    integer :: set, item, first, s
    integer(int64) :: first_offset, offset
    logical :: is_known
    set = node(n)%child
    do while (set > 0)
      item = node(set)%child
      first = 0
      first_offset = 0
      do while (item > 0)
        call find_place(node(item)%child, s, offset, is_known)
        if (.not. is_known) call reject(node(item)%token, 'has to be a variable with constant indices')
        if (first == 0) then
          first = s
          first_offset = offset
        else
          call join(first, first_offset, s, offset, node(item)%token)
        end if
        item = node(item)%next
      end do
      set = node(set)%next
    end do
  end subroutine join_sets

  subroutine find_root(s, r, offset)                 ! offset: of s behind r
    integer, intent(in) :: s
    integer, intent(out) :: r
    integer(int64), intent(out) :: offset
    r = s
    offset = 0
    do while (root(r) > 0)
      offset = offset + distance(r)
      r = root(r)
    end do
  end subroutine find_root

  subroutine join(a, a_offset, b, b_offset, t)       ! the byte a_offset of a and the byte b_offset of b are the same
    integer, intent(in) :: a, b, t
    integer(int64), intent(in) :: a_offset, b_offset
    integer :: a_root, b_root
    integer(int64) :: a_place, b_place
    call find_root(a, a_root, a_place)
    call find_root(b, b_root, b_place)
    a_place = a_place + a_offset
    b_place = b_place + b_offset
    if (a_root == b_root) then
      if (a_place /= b_place) call reject(t, 'stands already at another place of the same memory')
      storage(a)%group = 1
      storage(b)%group = 1
      return
    end if
    root(b_root) = a_root
    distance(b_root) = a_place - b_place
    storage(a)%group = 1                             ! gets its number later
    storage(b)%group = 1
  end subroutine join

  subroutine add_common(n)                           ! common /b/ x, y // z
    integer, intent(in) :: n
    integer :: child, name, s, b, p, i, alignment
    child = node(n)%child
    name = 0
    do while (child > 0)
      if (node(child)%kind /= r_common_block_object) then
        name = 0
        if (node(child)%token > 0) name = token(node(child)%token)%value
      else
        s = node(node(child)%child)%symbol
        b = 0
        do i = 1, blocks
          if (block_name(i) == name) b = i
        end do
        if (b == 0) then
          if (blocks == block_limit) call reject(node(child)%token, 'too many common blocks')
          blocks = blocks + 1
          b = blocks
          block_name(b) = name
          block_first(b) = s
        end if
        p = 0
        do i = positions, 1, -1
          if (position_block(i) == b .and. position_scope(i) == symbol(s)%scope) p = i
        end do
        if (p == 0) then
          if (positions == position_limit) call reject(node(child)%token, 'too many common blocks')
          positions = positions + 1
          p = positions
          position_block(p) = b
          position_scope(p) = symbol(s)%scope
          position(p) = 0
        end if
        if (.not. packs_commons) then                ! as gfortran and C place it
          alignment = 8
          if (.not. is_box(s) .and. .not. symbol(s)%is_procedure) alignment = alignment_of(symbol(s)%type)
          position(p) = alignment*((position(p) + alignment - 1)/alignment)
        end if
        call join(block_first(b), position(p), s, 0_int64, node(child)%token)
        position(p) = position(p) + variable_bytes(s)
      end if
      child = node(child)%next
    end do
  end subroutine add_common

  subroutine number_groups()
    integer :: s, r, g, b
    logical, allocatable :: is_block(:)
    integer(int64) :: offset
    do s = 1, symbols_used                           ! the roots first
      if (storage(s)%group == 0) cycle
      call find_root(s, r, offset)
      storage(r)%group = 1
    end do
    do s = 1, symbols_used
      if (storage(s)%group == 0 .or. root(s) /= 0) cycle
      if (groups == group_limit) call reject(symbol(s)%token, 'too many variables with common memory')
      groups = groups + 1
      group(groups)%first = 0
      group(groups)%behind = 0
      group(groups)%is_saved = .false.
      call new_name(group(groups)%name)
      storage(s)%group = groups
    end do
    do s = 1, symbols_used
      if (storage(s)%group == 0) cycle
      call find_root(s, r, offset)
      g = storage(r)%group
      storage(s)%group = g
      storage(s)%offset = offset
      group(g)%first = min(group(g)%first, offset)
      group(g)%behind = max(group(g)%behind, offset + variable_bytes(s))
      if (symbol(s)%is_saved) group(g)%is_saved = .true.
    end do
    allocate (is_block(groups + 1))
    do g = 1, groups
      is_block(g) = .false.
    end do
    do b = 1, blocks                                 ! nothing stands in front of a common block
      call find_root(block_first(b), r, offset)
      g = storage(r)%group
      group(g)%first = offset
      is_block(g) = .true.
    end do
    do g = 1, groups                                 ! a large one is no part of the stack
      if (.not. is_block(g)) group(g)%first = 8*((group(g)%first - 7)/8)
      if (group(g)%behind - group(g)%first > 65536) group(g)%is_saved = .true.
    end do
    do s = 1, symbols_used
      g = storage(s)%group
      if (g == 0) cycle
      storage(s)%offset = storage(s)%offset - group(g)%first
      if (group(g)%is_saved) symbol(s)%is_saved = .true.
    end do
  end subroutine number_groups

end module shared_storage
